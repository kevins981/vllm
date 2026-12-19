# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import asyncio
import copy
import inspect
import itertools
import weakref
from collections import defaultdict, deque
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Final, Literal, cast, overload

import jinja2
import jinja2.ext
import jinja2.meta
import jinja2.nodes
import jinja2.parser
import jinja2.sandbox
import torch
from typing_extensions import override

from vllm import envs
from vllm.exceptions import ChatTemplateResolutionError, VLLMValidationError
from vllm.inputs import EmbedsPrompt
from vllm.inputs.engine import MultiModalInput
from vllm.logger import init_logger
from vllm.multimodal.hasher import MultiModalHasher
from vllm.multimodal.inputs import (
    MultiModalFieldElem,
    MultiModalKwargsItem,
    MultiModalKwargsItems,
    MultiModalSharedField,
    PlaceholderRange,
)
from vllm.multimodal.processing.processor import (
    PromptReplacement,
    apply_token_matches,
    find_mm_placeholders,
)
from vllm.renderers.chat_utils import (
    PROMPT_EMBEDS_PLACEHOLDER_TOKEN,
    load_chat_template,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.renderers.chat_utils.content_parser import (
    PROMPT_EMBEDS_PLACEHOLDER_ID_PREFIX,
)
from vllm.tokenizers.hf import HfTokenizer
from vllm.transformers_utils.chat_templates import (
    get_chat_template_fallback_path,
    get_chat_template_override_path,
)
from vllm.transformers_utils.processor import cached_get_processor
from vllm.utils.async_utils import make_async
from vllm.utils.func_utils import supports_kw

from .base import BaseRenderer
from .inputs.preprocess import parse_dec_only_prompt

if TYPE_CHECKING:
    from collections.abc import Set

    from vllm.config import ModelConfig, VllmConfig
    from vllm.inputs import MultiModalDataDict, MultiModalUUIDDict, TokensPrompt
    from vllm.inputs.engine import TokensInput
    from vllm.multimodal.processing.processor import (
        MultiModalPromptUpdates,
        ResolvedPromptUpdate,
    )
    from vllm.renderers.chat_utils import (
        ChatCompletionMessageParam,
        ChatTemplateContentFormat,
        ChatTemplateContentFormatOption,
        ConversationMessage,
    )

    from .inputs import DictPrompt
    from .params import ChatParams

logger = init_logger(__name__)


# Cache of `tokenizer -> prompt_embeds placeholder token ID`. Keyed by the
# tokenizer object (not `id(tokenizer)`) so a fresh tokenizer landing at a
# recycled memory address can't pick up a stale tid. Entries evict atomically
# with the tokenizer's garbage-collection.
_PROMPT_EMBEDS_PLACEHOLDER_TOKEN_ID_CACHE: Final[
    weakref.WeakKeyDictionary[HfTokenizer, int]
] = weakref.WeakKeyDictionary()
_PROMPT_EMBEDS_PLACEHOLDER_TOKEN_ID_ERROR: Final[str] = (
    "Expected {token!r} to tokenize to exactly 1 token, got {num_ids} ({ids!r})."
)
_PROMPT_EMBEDS_PLACEHOLDER_SPAN_MISMATCH_ERROR: Final[str] = (
    "Expected {expected} prompt_embeds placeholder spans in the "
    "tokenized prompt, found {actual}."
)
_MISSING_PROMPT_TOKEN_IDS_ERROR: Final[str] = (
    "Expected prompt_token_ids in rendered prompt when prompt_embeds "
    "are present. This indicates the chat template was invoked with "
    "tokenize=False."
)
_TOKENIZE_OVERRIDE_WARNING: Final[str] = (
    "Overriding `tokenize=False` to `True` because `prompt_embeds` "
    "post-processing requires tokenized IDs."
)


def _filter_prompt_embeds_by_template(
    conversation: list[ConversationMessage],
    prompt_embeds_tensors: list[torch.Tensor],
    rendered: str,
) -> tuple[list[torch.Tensor], list[ConversationMessage]]:
    """Drop embeddings whose placeholders are omitted by the chat template."""
    markers = [
        f"{PROMPT_EMBEDS_PLACEHOLDER_ID_PREFIX}{index}__"
        for index in range(len(prompt_embeds_tensors))
    ]

    def normalize_placeholders(value: Any) -> Any:
        if isinstance(value, str):
            for marker in markers:
                value = value.replace(marker, PROMPT_EMBEDS_PLACEHOLDER_TOKEN)
            return value
        if isinstance(value, list):
            return [normalize_placeholders(item) for item in value]
        if isinstance(value, dict):
            return {key: normalize_placeholders(item) for key, item in value.items()}
        return value

    visible_markers: list[tuple[int, torch.Tensor]] = []
    for marker, tensor in zip(markers, prompt_embeds_tensors, strict=True):
        occurrences = rendered.count(marker)
        if occurrences > 1:
            raise ValueError(
                f"Chat template rendered prompt_embeds placeholder {marker!r} "
                f"{occurrences} times; each placeholder must appear at most once."
            )
        if occurrences == 1:
            visible_markers.append((rendered.index(marker), tensor))
    visible_tensors = [
        tensor for _, tensor in sorted(visible_markers, key=lambda item: item[0])
    ]
    normalized_conversation = normalize_placeholders(copy.deepcopy(conversation))
    return visible_tensors, normalized_conversation


def _ensure_prompt_embeds_placeholder_token(tokenizer: HfTokenizer) -> int:
    """Register `PROMPT_EMBEDS_PLACEHOLDER_TOKEN` as a special token and return
    its token ID."""
    cached = _PROMPT_EMBEDS_PLACEHOLDER_TOKEN_ID_CACHE.get(tokenizer)
    if cached is not None:
        return cached

    tokenizer.add_special_tokens(
        {"additional_special_tokens": [PROMPT_EMBEDS_PLACEHOLDER_TOKEN]}
    )

    ids = tokenizer.encode(PROMPT_EMBEDS_PLACEHOLDER_TOKEN, add_special_tokens=False)
    if len(ids) != 1:
        raise RuntimeError(
            _PROMPT_EMBEDS_PLACEHOLDER_TOKEN_ID_ERROR.format(
                token=PROMPT_EMBEDS_PLACEHOLDER_TOKEN,
                num_ids=len(ids),
                ids=ids,
            )
        )

    token_id = ids[0]
    _PROMPT_EMBEDS_PLACEHOLDER_TOKEN_ID_CACHE[tokenizer] = token_id
    return token_id


def _build_prompt_embeds_updates(
    prompt_embeds_tensors: Sequence[torch.Tensor],
    placeholder_token_id: int,
) -> MultiModalPromptUpdates:
    """Build `MultiModalPromptUpdates` for `prompt_embeds` expansion.

    Each tensor produces a `PromptReplacement` that maps
    `[placeholder_token_id]` -> `[placeholder_token_id] x N`
    (where `N = tensor.shape[0]`).
    """
    updates: list[Sequence[ResolvedPromptUpdate]] = []
    for i, tensor in enumerate(prompt_embeds_tensors):
        update = PromptReplacement(
            modality="prompt_embeds",
            target=[placeholder_token_id],
            replacement=[placeholder_token_id] * tensor.shape[0],
        )
        updates.append([update.resolve(item_idx=i)])
    return {"prompt_embeds": updates}


def _expand_prompt_embeds_placeholders(
    token_ids: list[int],
    mm_prompt_updates: MultiModalPromptUpdates,
) -> list[int]:
    """Expand each 1-token `prompt_embeds` sentinel into an N-token span.

    Uses `apply_token_matches`.  Each single placeholder token in
    `token_ids` is replaced with a consecutive span of
    `tensor.shape[0]` copies, following tensors in order.
    """
    expanded, _ = apply_token_matches(token_ids, mm_prompt_updates)
    return expanded


def _build_prompt_embeds_positions(
    token_ids: list[int],
    num_tensors: int,
    mm_prompt_updates: MultiModalPromptUpdates,
) -> list[tuple[int, int]]:
    """Locate each prompt_embeds placeholder span in `token_ids`.

    Expects `token_ids` to already contain expanded N-token spans.
    Returns `[(start_idx, length), ...]` aligned with the tensors.
    """
    placeholders = find_mm_placeholders(token_ids, mm_prompt_updates)
    features = placeholders.get("prompt_embeds", [])

    if len(features) != num_tensors:
        raise ValueError(
            _PROMPT_EMBEDS_PLACEHOLDER_SPAN_MISMATCH_ERROR.format(
                expected=num_tensors,
                actual=len(features),
            )
        )

    return [(f.start_idx, f.length) for f in features]


def _build_mixed_prompt_embeds(
    token_ids: list[int],
    prompt_embeds_tensors: Sequence[torch.Tensor],
    positions: list[tuple[int, int]],
) -> tuple[torch.Tensor, list[bool]]:
    """Build the full-length `prompt_embeds` tensor and the `is_token_ids`
    mask aligned to `token_ids`."""
    total_len = len(token_ids)
    hidden_size = prompt_embeds_tensors[0].shape[1]
    dtype = prompt_embeds_tensors[0].dtype

    full_embeds = torch.zeros(total_len, hidden_size, dtype=dtype)
    is_token_ids = torch.ones(total_len, dtype=torch.bool)

    for (start, length), tensor in zip(positions, prompt_embeds_tensors, strict=True):
        full_embeds[start : start + length] = tensor
        is_token_ids[start : start + length] = False

    return full_embeds, is_token_ids.tolist()


_PROCESSOR_CHAT_TEMPLATES = dict[tuple[str, str | None, str | None, bool], str | None]()
"""
Used in `_try_get_processor_chat_template` to avoid calling
`cached_get_processor` again if the processor fails to be loaded.

This is needed because `lru_cache` does not cache when an exception happens.
"""


def _try_get_processor_chat_template(
    tokenizer: HfTokenizer,
    *,
    revision: str | None,
    code_revision: str | None,
    trust_remote_code: bool,
) -> str | None:
    cache_key = (
        tokenizer.name_or_path,
        revision,
        code_revision,
        trust_remote_code,
    )
    if cache_key in _PROCESSOR_CHAT_TEMPLATES:
        return _PROCESSOR_CHAT_TEMPLATES[cache_key]

    from transformers import ProcessorMixin, PythonBackend, TokenizersBackend

    try:
        processor = cached_get_processor(
            tokenizer.name_or_path,
            processor_cls=(PythonBackend, TokenizersBackend, ProcessorMixin),
            revision=revision,
            code_revision=code_revision,
            trust_remote_code=trust_remote_code,
        )
        if (
            isinstance(processor, ProcessorMixin)
            and hasattr(processor, "chat_template")
            and (chat_template := processor.chat_template) is not None
        ):
            if isinstance(chat_template, dict) and "default" in chat_template:
                chat_template = chat_template["default"]
            if not isinstance(chat_template, str):
                raise TypeError(
                    "Expected a str or a dict with a 'default' entry, "
                    f"got {type(chat_template).__name__}"
                )
            _PROCESSOR_CHAT_TEMPLATES[cache_key] = chat_template
            return chat_template
    except Exception:
        logger.debug(
            "Failed to load AutoProcessor chat template for %s",
            tokenizer.name_or_path,
            exc_info=True,
        )

    _PROCESSOR_CHAT_TEMPLATES[cache_key] = None
    return None


def resolve_chat_template(
    tokenizer: HfTokenizer,
    chat_template: str | None,
    tools: list[dict[str, Any]] | None,
    *,
    model_config: ModelConfig,
) -> str | None:
    # 1st priority: The given chat template
    if chat_template is not None:
        # Resolve template names (e.g. "tool_use") to actual Jinja content
        # so that downstream kwargs detection can parse template variables.
        return tokenizer.get_chat_template(chat_template, tools=tools)

    # Predefined templates that replace the ones shipped on HF Hub
    path = get_chat_template_override_path(
        model_type=model_config.hf_config.model_type,
        tokenizer_name_or_path=tokenizer.name_or_path,
    )
    if path is not None:
        return load_chat_template(path)

    # 2nd priority: AutoProcessor chat template, unless tool calling is enabled
    if tools is None:
        chat_template = _try_get_processor_chat_template(
            tokenizer,
            revision=model_config.tokenizer_revision,
            code_revision=(
                model_config.code_revision
                if model_config.tokenizer == model_config.model
                else None
            ),
            trust_remote_code=model_config.trust_remote_code,
        )
        if chat_template is not None:
            return chat_template

    # 3rd priority: AutoTokenizer chat template
    try:
        return tokenizer.get_chat_template(chat_template, tools=tools)
    except Exception:
        logger.debug(
            "Failed to load AutoTokenizer chat template for %s",
            tokenizer.name_or_path,
            exc_info=True,
        )

    # 4th priority: Predefined fallbacks
    path = get_chat_template_fallback_path(
        model_type=model_config.hf_config.model_type,
        tokenizer_name_or_path=tokenizer.name_or_path,
    )
    if path is not None:
        logger.info_once(
            "Loading chat template fallback for %s as there isn't one "
            "defined on HF Hub.",
            tokenizer.name_or_path,
        )
        chat_template = load_chat_template(path)
    else:
        logger.debug_once(
            "There is no chat template fallback for %s", tokenizer.name_or_path
        )

    return chat_template


def _is_var_access(node: jinja2.nodes.Node, varname: str) -> bool:
    if isinstance(node, jinja2.nodes.Name):
        return node.ctx == "load" and node.name == varname

    # `ns.rest` matches the dotted alias "ns.rest".
    if isinstance(node, jinja2.nodes.Getattr) and "." in varname:
        base, _, attr = varname.rpartition(".")
        return node.attr == attr and _is_var_access(node.node, base)

    return False


def _is_attr_access(node: jinja2.nodes.Node, varname: str, key: str) -> bool:
    if isinstance(node, jinja2.nodes.Getitem):
        return (
            _is_var_access(node.node, varname)
            and isinstance(node.arg, jinja2.nodes.Const)
            and node.arg.value == key
        )

    if isinstance(node, jinja2.nodes.Getattr):
        return _is_var_access(node.node, varname) and node.attr == key

    return False


def _is_var_or_elems_access(
    node: jinja2.nodes.Node,
    varname: str,
    key: str | None = None,
) -> bool:
    if isinstance(node, jinja2.nodes.Filter):
        return node.node is not None and _is_var_or_elems_access(
            node.node, varname, key
        )
    if isinstance(node, jinja2.nodes.Test):
        return _is_var_or_elems_access(node.node, varname, key)

    if isinstance(node, jinja2.nodes.Getitem) and isinstance(
        node.arg, jinja2.nodes.Slice
    ):
        return _is_var_or_elems_access(node.node, varname, key)

    return _is_attr_access(node, varname, key) if key else _is_var_access(node, varname)


def _attr_dotted_name(node: jinja2.nodes.Node) -> str | None:
    """Render an attribute-assignment target like `ns.rest` as a dotted name."""
    if isinstance(node, jinja2.nodes.NSRef):
        return f"{node.name}.{node.attr}"
    parts = []
    while isinstance(node, jinja2.nodes.Getattr):
        parts.append(node.attr)
        node = node.node
    if isinstance(node, jinja2.nodes.Name):
        parts.append(node.name)
        return ".".join(reversed(parts))
    return None


def _iter_nodes_assign_var_or_elems(root: jinja2.nodes.Node, varname: str):
    # Global variable that is implicitly defined at the root
    yield root, varname

    # Iterative BFS
    seen = {varname}
    related_varnames = deque([varname])
    while related_varnames:
        related_varname = related_varnames.popleft()

        for assign_ast in root.find_all(jinja2.nodes.Assign):
            lhs = assign_ast.target
            rhs = assign_ast.node

            if isinstance(lhs, jinja2.nodes.Name) and _is_var_or_elems_access(
                rhs, related_varname
            ):
                yield assign_ast, lhs.name

                # Avoid infinite looping for self-assignment
                if lhs.name != related_varname and lhs.name not in seen:
                    seen.add(lhs.name)
                    related_varnames.append(lhs.name)

            # Namespace aliases: `namespace(rest=messages)` or `ns.rest = messages`.
            aliases: list[str] = []
            if (
                isinstance(lhs, jinja2.nodes.Name)
                and isinstance(rhs, jinja2.nodes.Call)
                and isinstance(rhs.node, jinja2.nodes.Name)
                and rhs.node.name == "namespace"
            ):
                aliases = [
                    f"{lhs.name}.{kwarg.key}"
                    for kwarg in rhs.kwargs
                    if _is_var_or_elems_access(kwarg.value, related_varname)
                ]
            elif isinstance(
                lhs, (jinja2.nodes.Getattr, jinja2.nodes.NSRef)
            ) and _is_var_or_elems_access(rhs, related_varname):
                dotted = _attr_dotted_name(lhs)
                aliases = [dotted] if dotted is not None else []

            for alias in aliases:
                yield assign_ast, alias
                if alias != related_varname and alias not in seen:
                    seen.add(alias)
                    related_varnames.append(alias)


# NOTE: The proper way to handle this is to build a CFG so that we can handle
# the scope in which each variable is defined, but that is too complicated
def _iter_nodes_assign_messages_item(root: jinja2.nodes.Node):
    messages_varnames = [
        varname for _, varname in _iter_nodes_assign_var_or_elems(root, "messages")
    ]

    # Search for {%- for message in messages -%} loops
    for loop_ast in root.find_all(jinja2.nodes.For):
        loop_iter = loop_ast.iter
        loop_target = loop_ast.target

        for varname in messages_varnames:
            if _is_var_or_elems_access(loop_iter, varname):
                assert isinstance(loop_target, jinja2.nodes.Name)
                yield loop_ast, loop_target.name
                break


def _iter_nodes_assign_content_item(root: jinja2.nodes.Node):
    """Yield loops that iterate over message content or macro-bound content."""
    message_varnames = [
        varname for _, varname in _iter_nodes_assign_messages_item(root)
    ]

    # Track macro parameters that receive message.content as an argument.
    # Some templates pass message.content through a macro parameter whose
    # name is not literally "content".
    macro_content_params_by_loop: dict[int, set[str]] = {}
    loops_in_macros: set[int] = set()
    for macro_node in root.find_all(jinja2.nodes.Macro):
        macro_param_names = {arg.name for arg in macro_node.args}
        macro_content_params: set[str] = set()
        for call_node in root.find_all(jinja2.nodes.Call):
            if (
                isinstance(call_node.node, jinja2.nodes.Name)
                and call_node.node.name == macro_node.name
            ):
                for i, arg in enumerate(call_node.args):
                    if i < len(macro_node.args) and any(
                        _is_var_or_elems_access(arg, varname, "content")
                        for varname in message_varnames
                    ):
                        macro_content_params.add(macro_node.args[i].name)
                for kwarg in call_node.kwargs:
                    if (
                        isinstance(kwarg, jinja2.nodes.Keyword)
                        and kwarg.key in macro_param_names
                        and any(
                            _is_var_or_elems_access(kwarg.value, varname, "content")
                            for varname in message_varnames
                        )
                    ):
                        macro_content_params.add(kwarg.key)

        for loop_ast in macro_node.find_all(jinja2.nodes.For):
            loops_in_macros.add(id(loop_ast))
            if macro_content_params:
                macro_content_params_by_loop[id(loop_ast)] = macro_content_params

    # Search for {%- for content in message['content'] -%} loops
    # or {%- for item in content -%} loops
    for loop_ast in root.find_all(jinja2.nodes.For):
        loop_iter = loop_ast.iter
        loop_target = loop_ast.target

        for varname in message_varnames:
            if _is_var_or_elems_access(loop_iter, varname, "content"):
                assert isinstance(loop_target, jinja2.nodes.Name)
                yield loop_ast, loop_target.name
                break
        else:
            macro_content_params_for_loop = macro_content_params_by_loop.get(
                id(loop_ast)
            )
            if (
                isinstance(loop_iter, jinja2.nodes.Name)
                and macro_content_params_for_loop is not None
                and loop_iter.name in macro_content_params_for_loop
            ):
                assert isinstance(loop_target, jinja2.nodes.Name)
                yield loop_ast, loop_target.name
                continue

            if (
                id(loop_ast) not in loops_in_macros
                and isinstance(loop_iter, jinja2.nodes.Name)
                and loop_iter.name == "content"
            ):
                assert isinstance(loop_target, jinja2.nodes.Name)
                yield loop_ast, loop_target.name


def _try_extract_ast(chat_template: str) -> jinja2.nodes.Template | None:
    import transformers.utils.chat_template_utils as hf_chat_utils

    try:
        jinja_compiled = hf_chat_utils._compile_jinja_template(chat_template)
        return jinja_compiled.environment.parse(chat_template)
    except Exception:
        logger.exception("Error when compiling Jinja template")
        return None


@lru_cache(maxsize=32)
def _detect_content_format(
    chat_template: str,
    *,
    default: ChatTemplateContentFormat,
) -> ChatTemplateContentFormat:
    jinja_ast = _try_extract_ast(chat_template)
    if jinja_ast is None:
        return default

    try:
        next(_iter_nodes_assign_content_item(jinja_ast))
    except StopIteration:
        return "string"
    except Exception:
        logger.exception("Error when parsing AST of Jinja template")
        return default
    else:
        return "openai"


@lru_cache(maxsize=32)
def _detect_developer_role_support(chat_template: str) -> bool:
    return '"developer"' in chat_template or "'developer'" in chat_template


def _convert_developer_to_system(
    conversation: list[ConversationMessage],
) -> list[ConversationMessage]:
    converted: list[ConversationMessage] = []
    for msg in conversation:
        if msg["role"] == "developer":
            new_msg = dict(msg)
            new_msg["role"] = "system"
            new_msg.pop("tools", None)
            converted.append(new_msg)  # type: ignore[arg-type]
        else:
            converted.append(msg)
    return converted


def _consolidate_system_messages(
    conversation: list[ConversationMessage],
) -> list[ConversationMessage]:
    """Merge all system messages into one at position 0.

    Some chat templates (e.g. Qwen 3.6) require the system message to be the
    very first message.  After developer-to-system conversion, system messages
    may appear at non-first positions; this merges them into a single message.
    """
    system_contents: list[str] = []
    non_system: list[ConversationMessage] = []
    needs_consolidation = False
    for i, msg in enumerate(conversation):
        if msg["role"] == "system":
            if i > 0 or system_contents:
                needs_consolidation = True
            content = msg.get("content", "")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict) and "text" in part:
                        parts.append(part["text"])
                    elif isinstance(part, str):
                        parts.append(part)
                content = "\n".join(parts)
            if content:
                system_contents.append(content)
        else:
            non_system.append(msg)

    if not needs_consolidation:
        return conversation

    merged: ConversationMessage = {
        "role": "system",
        "content": "\n\n".join(system_contents),
    }
    return [merged, *non_system]


_CONTENT_FORMATS_MAXSIZE = 32
_CONTENT_FORMATS = dict[
    tuple[str | None, bool, str, str | None, str | None, bool],
    "ChatTemplateContentFormat",
]()
"""
Used in `_resolve_chat_template_content_format` to avoid resolving and parsing
the chat template on every request.

`lru_cache` cannot be used because `tools` is a list and `ModelConfig` defines
`__eq__` without `__hash__`, so the key holds the fields `resolve_chat_template`
selects the template by. Only the presence of `tools` is part of it: it decides
whether the processor template is tried, and its contents never reach the AST.
"""


def _resolve_chat_template_content_format(
    chat_template: str | None,
    tools: list[dict[str, Any]] | None,
    tokenizer: HfTokenizer,
    *,
    model_config: ModelConfig,
) -> ChatTemplateContentFormat:
    cache_key = (
        chat_template,
        tools is None,
        tokenizer.name_or_path,
        model_config.revision,
        model_config.code_revision,
        model_config.trust_remote_code,
    )
    if (cached_format := _CONTENT_FORMATS.get(cache_key)) is not None:
        return cached_format

    resolved_chat_template = resolve_chat_template(
        tokenizer,
        chat_template=chat_template,
        tools=tools,
        model_config=model_config,
    )

    jinja_text = (
        resolved_chat_template
        if isinstance(resolved_chat_template, str)
        else load_chat_template(chat_template, is_literal=True)
    )

    detected_format = (
        "string"
        if jinja_text is None
        else _detect_content_format(jinja_text, default="string")
    )

    # Requests may carry their own chat template, so bound the cache.
    if len(_CONTENT_FORMATS) >= _CONTENT_FORMATS_MAXSIZE:
        _CONTENT_FORMATS.clear()
    _CONTENT_FORMATS[cache_key] = detected_format

    return detected_format


def resolve_chat_template_content_format(
    chat_template: str | None,
    tools: list[dict[str, Any]] | None,
    given_format: ChatTemplateContentFormatOption,
    tokenizer: HfTokenizer,
    *,
    model_config: ModelConfig,
) -> ChatTemplateContentFormat:
    detected_format = _resolve_chat_template_content_format(
        chat_template,
        tools,
        tokenizer,
        model_config=model_config,
    )

    if given_format == "auto":
        logger.info_once(
            "Detected the chat template content format to be '%s'. "
            "You can set `--chat-template-content-format` to override this.",
            detected_format,
        )
    elif given_format != detected_format:
        logger.warning_once(
            "You specified `--chat-template-content-format %s` "
            "which is different from the detected format '%s'. "
            "If our automatic detection is incorrect, please consider "
            "opening a GitHub issue so that we can improve it: "
            "https://github.com/vllm-project/vllm/issues/new/choose",
            given_format,
            detected_format,
        )

    return detected_format if given_format == "auto" else given_format


# adapted from https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/utils/chat_template_utils.py#L398-L412
# only preserve the parse function used to resolve chat template kwargs
class AssistantTracker(jinja2.ext.Extension):
    tags = {"generation"}

    def parse(self, parser: jinja2.parser.Parser) -> jinja2.nodes.Node:
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        call = self.call_method("_generation_support")
        call_block = jinja2.nodes.CallBlock(call, [], [], body)
        return call_block.set_lineno(lineno)


def _resolve_chat_template_kwargs(chat_template: str) -> Set[str]:
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[AssistantTracker, jinja2.ext.loopcontrols],
    )
    parsed_content = env.parse(chat_template)
    template_vars = jinja2.meta.find_undeclared_variables(parsed_content)
    return template_vars


_cached_resolve_chat_template_kwargs = lru_cache(_resolve_chat_template_kwargs)


@lru_cache
def _get_hf_base_chat_template_params() -> frozenset[str]:
    from transformers import PythonBackend

    # Get standard parameters from HuggingFace's base tokenizer class.
    # This dynamically extracts parameters from PythonBackend's
    # apply_chat_template method, ensuring compatibility with tokenizers
    # that use **kwargs to receive standard parameters.

    # Read signature from HF's base class - the single source of truth
    base_sig = inspect.signature(PythonBackend.apply_chat_template)

    # Exclude VAR_KEYWORD (**kwargs) and VAR_POSITIONAL (*args) placeholders
    return frozenset(
        p.name
        for p in base_sig.parameters.values()
        if p.kind
        not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
    )


def resolve_chat_template_kwargs(
    tokenizer: HfTokenizer,
    chat_template: str,
    chat_template_kwargs: dict[str, Any],
    raise_on_unexpected: bool = True,
) -> dict[str, Any]:
    # We exclude chat_template from kwargs here, because
    # chat template has been already resolved at this stage
    unexpected_vars = {"chat_template", "tokenize"}
    if raise_on_unexpected and (
        unexpected_in_kwargs := unexpected_vars & chat_template_kwargs.keys()
    ):
        raise ValueError(
            "Found unexpected chat template kwargs from request: "
            f"{unexpected_in_kwargs}"
        )

    fn_kw = {
        k
        for k in chat_template_kwargs
        if supports_kw(tokenizer.apply_chat_template, k, allow_var_kwargs=False)
    }
    template_vars = _cached_resolve_chat_template_kwargs(chat_template)

    # Allow standard HF parameters even if tokenizer uses **kwargs to receive them
    hf_base_params = _get_hf_base_chat_template_params()

    accept_vars = (fn_kw | template_vars | hf_base_params) - unexpected_vars
    return {k: v for k, v in chat_template_kwargs.items() if k in accept_vars}


def _template_error_reason(exc: BaseException) -> str:
    # Extract the most specific reason from a chat template error chain.
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, jinja2.TemplateError):
            return str(current)
        current = current.__cause__ or current.__context__
    return str(exc)


@overload
def safe_apply_chat_template(
    model_config: ModelConfig,
    tokenizer: HfTokenizer,
    conversation: list[ConversationMessage],
    *,
    tools: list[dict[str, Any]] | None = ...,
    chat_template: str | None = ...,
    tokenize: Literal[True] = ...,
    **kwargs,
) -> list[int]: ...
@overload
def safe_apply_chat_template(
    model_config: ModelConfig,
    tokenizer: HfTokenizer,
    conversation: list[ConversationMessage],
    *,
    tools: list[dict[str, Any]] | None = ...,
    chat_template: str | None = ...,
    tokenize: Literal[False] = ...,
    **kwargs,
) -> str: ...
def safe_apply_chat_template(
    model_config: ModelConfig,
    tokenizer: HfTokenizer,
    conversation: list[ConversationMessage],
    *,
    tools: list[dict[str, Any]] | None = None,
    chat_template: str | None = None,
    tokenize: bool = True,
    **kwargs,
) -> str | list[int]:
    chat_template = resolve_chat_template(
        tokenizer,
        chat_template=chat_template,
        tools=tools,
        model_config=model_config,
    )
    if chat_template is None:
        raise ChatTemplateResolutionError(
            "As of transformers v4.44, default chat template is no longer "
            "allowed, so you must provide a chat template if the tokenizer "
            "does not define one."
        )
    if any(
        msg["role"] == "developer" for msg in conversation
    ) and not _detect_developer_role_support(chat_template):
        conversation = _convert_developer_to_system(conversation)
        conversation = _consolidate_system_messages(conversation)
        logger.info_once(
            "Chat template does not support the 'developer' message role. "
            "Converting developer messages to 'system' role.",
        )
    resolved_kwargs = resolve_chat_template_kwargs(
        tokenizer=tokenizer,
        chat_template=chat_template,
        chat_template_kwargs=kwargs,
    )

    # transformers v5 changed the default of `return_dict` to True, which
    # makes `apply_chat_template(tokenize=True)` return a `BatchEncoding`
    # instead of `list[int]`. Force `return_dict=False` so downstream code
    # that expects a flat token list (e.g. `parse_dec_only_prompt`) works
    # consistently across v4 and v5.
    if tokenize and "return_dict" not in resolved_kwargs:
        resolved_kwargs["return_dict"] = False

    try:
        plain = tokenizer.apply_chat_template(
            conversation=conversation,  # type: ignore[arg-type]
            tools=tools,  # type: ignore[arg-type]
            chat_template=chat_template,
            tokenize=tokenize,
            **resolved_kwargs,
        )
    except Exception as e:
        # Chat templates reject invalid user input (e.g. an unsupported
        # `reasoning_effort` value) by raising from within the template.
        # Surface those as a 400 Bad Request carrying the template's own
        # reason (which typically lists the supported values) instead of a
        # 500 or any generic upstream wrapper message.
        logger.warning("Chat template rejected the request: %s", e)
        raise VLLMValidationError(_template_error_reason(e)) from e

    return plain


def rebuild_mm_uuids_from_mm_data(
    mm_uuids: MultiModalUUIDDict,
    mm_data: MultiModalDataDict,
) -> MultiModalUUIDDict:
    """Rebuild mm_uuids after vision_chunk processing.

    When videos are split into chunks, the original UUIDs need to be updated
    to reflect the new UUIDs generated for each chunk.

    Args:
        mm_uuids: Original UUIDs dictionary
        mm_data: Processed multimodal data with vision_chunk items

    Returns:
        Updated UUIDs dictionary with chunk UUIDs

    """
    vision_chunks = mm_data.get("vision_chunk")
    if vision_chunks is None:
        return mm_uuids

    assert all(isinstance(item, dict) for item in vision_chunks), (
        "Expected all vision_chunk items to be dicts"
    )
    vision_chunks = cast(list[dict[str, Any]], vision_chunks)

    # One entry per item; None means the item is hashed by content.
    mm_uuids = dict(mm_uuids)
    mm_uuids["vision_chunk"] = [item.get("uuid") for item in vision_chunks]

    return mm_uuids


def build_video_prompts_from_mm_data(
    mm_data: MultiModalDataDict,
) -> list[str]:
    """Build video prompts from vision_chunk data.

    Collects prompts from video chunks and groups them by video_idx.

    Args:
        mm_data: Processed multimodal data with vision_chunk items

    Returns:
        List of video prompts, one per video.

    """
    vision_chunks = mm_data.get("vision_chunk")
    if vision_chunks is None:
        return []

    # Group chunks by video_idx
    video_prompts_dict: dict[int, list[str]] = defaultdict(list)

    for item in vision_chunks:
        # vision_chunk items are always dicts (VisionChunkImage/VisionChunkVideo)
        assert isinstance(item, dict)
        if item.get("type") == "video_chunk":
            video_idx = item.get("video_idx", 0)
            prompt = item.get("prompt", "")
            video_prompts_dict[video_idx].append(prompt)

    # Build prompts in video order
    video_prompts = [
        "".join(video_prompts_dict[video_idx])
        for video_idx in sorted(video_prompts_dict.keys())
    ]

    return video_prompts


def replace_vision_chunk_video_placeholder(
    prompt_raw: str | list[int],
    mm_data: MultiModalDataDict,
    video_placeholder: str | None,
) -> str | list[int]:
    # get video placeholder, replace it with runtime video-chunk prompts
    if video_placeholder and isinstance(prompt_raw, str):
        video_prompts = build_video_prompts_from_mm_data(mm_data)

        # replace in order
        prompt_raw_parts = prompt_raw.split(video_placeholder)
        if len(prompt_raw_parts) == len(video_prompts) + 1:
            prompt_raw = "".join(
                itertools.chain.from_iterable(zip(prompt_raw_parts, video_prompts))
            )
            prompt_raw += prompt_raw_parts[-1]
        else:
            logger.warning(
                "Number of video placeholders (%d) does not match "
                "number of videos (%d) in the request.",
                len(prompt_raw_parts) - 1,
                len(video_prompts),
            )
    return prompt_raw


class HfRenderer(BaseRenderer[HfTokenizer]):
    def __init__(
        self,
        config: VllmConfig,
        tokenizer: HfTokenizer | None,
    ) -> None:
        super().__init__(config, tokenizer)

        self.use_unified_vision_chunk = getattr(
            config.model_config.hf_config, "use_unified_vision_chunk", False
        )

        self._apply_chat_template_async = make_async(
            safe_apply_chat_template, executor=self._executor
        )

    def _prepare_tokenizer(self, tokenizer: HfTokenizer) -> None:
        # Skip for mock configs
        if getattr(self.model_config, "enable_prompt_embeds", False):
            _ensure_prompt_embeds_placeholder_token(tokenizer)

    def _replace_executor(self) -> None:
        """Replace the inner render pool after a stuck worker.

        Called after a render timeout so that the stuck thread (which CPython
        cannot interrupt) does not permanently block all subsequent renders.
        The executor *object* is kept so `make_async` wrappers bound at
        init (tokenize, decode, pooling, derender) keep submitting work.
        The old inner pool is abandoned with wait=False — its thread will
        eventually finish or be reaped on process exit.
        """
        self._executor.replace_inner()
        logger.warning(
            "Chat template render timed out — executor pool replaced "
            "(%d worker(s)). The stuck thread may continue consuming "
            "CPU until the process exits.",
            self.model_config.renderer_num_workers,
        )

    async def _render_with_timeout(self, coro):
        """Run a template-rendering coroutine with a timeout.

        On timeout, replaces the executor so subsequent renders are not
        permanently blocked by the stuck thread.
        """
        timeout = envs.VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT
        if timeout <= 0:
            return await coro
        try:
            return await asyncio.wait_for(coro, timeout=timeout)
        except TimeoutError:
            self._replace_executor()
            raise TimeoutError(
                f"Chat template rendering timed out after "
                f"{timeout}s. This may indicate a malicious or "
                f"excessively complex template. Adjust "
                f"VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT to override."
            ) from None

    def _can_produce_offsets(self) -> bool:
        # Only fast tokenizers expose offset_mapping.
        return self.tokenizer is not None and self.tokenizer.is_fast

    def _resolve_content_format(self, params: ChatParams) -> ChatTemplateContentFormat:
        return resolve_chat_template_content_format(
            chat_template=params.chat_template,
            tools=params.chat_template_kwargs.get("tools"),
            given_format=params.chat_template_content_format,
            tokenizer=self.get_tokenizer(),
            model_config=self.model_config,
        )

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        model_config = self.model_config
        tokenizer = self.get_tokenizer()

        prompt_embeds_placeholder_token_id: int | None = None
        if model_config.enable_prompt_embeds:
            prompt_embeds_placeholder_token_id = (
                _ensure_prompt_embeds_placeholder_token(tokenizer)
            )

        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            model_config,
            content_format=self._resolve_content_format(params),
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        # prompt_embeds tensors are carried by the tracker through mm_data,
        # but they must NOT be fed to the MM processor (which would reject
        # the unknown key). Extract them here.
        prompt_embeds_tensors: list[torch.Tensor] | None = None
        if mm_data is not None and "prompt_embeds" in mm_data:
            prompt_embeds_tensors = list(
                cast(Sequence[torch.Tensor], mm_data["prompt_embeds"])
            )
            mm_data = {k: v for k, v in mm_data.items() if k != "prompt_embeds"}
            if not mm_data:
                mm_data = None

        chat_template_kwargs = params.get_apply_chat_template_kwargs()
        is_kv_fork_suffix = bool(chat_template_kwargs.pop("_kv_fork_suffix_only", False))
        chat_template_kwargs.pop("_kv_fork_reasoning_effort", None)
        if is_kv_fork_suffix:
            prompt_raw = self._render_kv_fork_suffix(
                conversation, chat_template_kwargs
            )
            return conversation, parse_dec_only_prompt(prompt_raw)
        if prompt_embeds_tensors:
            visibility_check_kwargs = chat_template_kwargs.copy()
            visibility_check_kwargs["tokenize"] = False
            rendered = safe_apply_chat_template(
                model_config,
                tokenizer,
                conversation,
                **visibility_check_kwargs,
            )
            assert isinstance(rendered, str)
            prompt_embeds_tensors, conversation = _filter_prompt_embeds_by_template(
                conversation,
                prompt_embeds_tensors,
                rendered,
            )

        if prompt_embeds_tensors:
            # prompt_embeds post-processing requires prompt_token_ids.
            if chat_template_kwargs.get("tokenize") is False:
                logger.warning_once(_TOKENIZE_OVERRIDE_WARNING)
            chat_template_kwargs["tokenize"] = True

        prompt_raw = safe_apply_chat_template(
            model_config,
            tokenizer,
            conversation,
            **chat_template_kwargs,
        )

        # NOTE: use_unified_vision_chunk is currently specific to Kimi-K2.5
        # model which uses unified vision chunks for both images and videos.
        if (
            self.use_unified_vision_chunk
            and mm_uuids is not None
            and mm_data is not None
        ):
            mm_uuids = rebuild_mm_uuids_from_mm_data(mm_uuids, mm_data)

            # get video placeholder, replace it with runtime video-chunk prompts
            video_placeholder = getattr(
                model_config.hf_config, "video_placeholder", None
            )
            prompt_raw = cast(
                list[int],
                replace_vision_chunk_video_placeholder(
                    prompt_raw,
                    mm_data,
                    video_placeholder,
                ),
            )

        prompt = parse_dec_only_prompt(prompt_raw)

        # When `prompt_embeds` is mixed with other modality data,
        # `_process_tokens` runs `_process_multimodal` first (expanding
        # `<|AUDIO|>` / `<|IMAGE|>` placeholders) and then
        # `_apply_prompt_embeds_to_engine_input` augments the result.
        # Stash the tensors and placeholder ID for that override to consume.
        if prompt_embeds_tensors and mm_data:
            assert prompt_embeds_placeholder_token_id is not None
            cast(dict, prompt)["_prompt_embeds"] = (
                prompt_embeds_tensors,
                prompt_embeds_placeholder_token_id,
            )
            if params.mm_processor_kwargs:
                cast(dict, prompt)["mm_processor_kwargs"] = params.mm_processor_kwargs
        elif prompt_embeds_tensors:
            # Pure mode: no other MM data, mutate prompt to EmbedsPrompt shape.
            assert prompt_embeds_placeholder_token_id is not None
            self._apply_prompt_embeds_to_prompt(
                prompt,
                prompt_embeds_tensors,
                prompt_embeds_placeholder_token_id,
            )

        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        model_config = self.model_config
        tokenizer = self.get_tokenizer()

        prompt_embeds_placeholder_token_id: int | None = None
        if model_config.enable_prompt_embeds:
            prompt_embeds_placeholder_token_id = (
                _ensure_prompt_embeds_placeholder_token(tokenizer)
            )

        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            model_config,
            content_format=self._resolve_content_format(params),
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        prompt_embeds_tensors: list[torch.Tensor] | None = None
        if mm_data is not None and "prompt_embeds" in mm_data:
            prompt_embeds_tensors = list(
                cast(Sequence[torch.Tensor], mm_data["prompt_embeds"])
            )
            mm_data = {k: v for k, v in mm_data.items() if k != "prompt_embeds"}
            if not mm_data:
                mm_data = None

        chat_template_kwargs = params.get_apply_chat_template_kwargs()
        is_kv_fork_suffix = bool(chat_template_kwargs.pop("_kv_fork_suffix_only", False))
        chat_template_kwargs.pop("_kv_fork_reasoning_effort", None)
        if is_kv_fork_suffix:
            prompt_raw = self._render_kv_fork_suffix(
                conversation, chat_template_kwargs
            )
            return conversation, parse_dec_only_prompt(prompt_raw)
        if prompt_embeds_tensors:
            visibility_check_kwargs = chat_template_kwargs.copy()
            visibility_check_kwargs["tokenize"] = False
            rendered = await self._render_with_timeout(
                self._apply_chat_template_async(
                    model_config,
                    tokenizer,
                    conversation,
                    **visibility_check_kwargs,
                )
            )
            assert isinstance(rendered, str)
            prompt_embeds_tensors, conversation = _filter_prompt_embeds_by_template(
                conversation,
                prompt_embeds_tensors,
                rendered,
            )

        if prompt_embeds_tensors:
            # prompt_embeds post-processing requires prompt_token_ids.
            if chat_template_kwargs.get("tokenize") is False:
                logger.warning_once(_TOKENIZE_OVERRIDE_WARNING)
            chat_template_kwargs["tokenize"] = True

        prompt_raw = await self._render_with_timeout(
            self._apply_chat_template_async(
                model_config,
                tokenizer,
                conversation,
                **chat_template_kwargs,
            )
        )

        # NOTE: use_unified_vision_chunk is currently specific to Kimi-K2.5
        # model which uses unified vision chunks for both images and videos.
        if (
            self.use_unified_vision_chunk
            and mm_uuids is not None
            and mm_data is not None
        ):
            mm_uuids = rebuild_mm_uuids_from_mm_data(mm_uuids, mm_data)

            # get video placeholder, replace it with runtime video-chunk prompts
            video_placeholder = getattr(
                model_config.hf_config, "video_placeholder", None
            )
            prompt_raw = cast(
                list[int],
                replace_vision_chunk_video_placeholder(
                    prompt_raw,
                    mm_data,
                    video_placeholder,
                ),
            )

        prompt = parse_dec_only_prompt(prompt_raw)

        # See `render_messages` for the rationale.
        if prompt_embeds_tensors and mm_data:
            assert prompt_embeds_placeholder_token_id is not None
            cast(dict, prompt)["_prompt_embeds"] = (
                prompt_embeds_tensors,
                prompt_embeds_placeholder_token_id,
            )
            if params.mm_processor_kwargs:
                cast(dict, prompt)["mm_processor_kwargs"] = params.mm_processor_kwargs
        elif prompt_embeds_tensors:
            assert prompt_embeds_placeholder_token_id is not None
            self._apply_prompt_embeds_to_prompt(
                prompt,
                prompt_embeds_tensors,
                prompt_embeds_placeholder_token_id,
            )

        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt

    def _render_kv_fork_suffix(
        self,
        conversation: list[ConversationMessage],
        chat_template_kwargs: dict[str, Any],
    ) -> list[int]:
        """Render continuation-only token IDs for a read-only KV fork.

        Prepends a minimal dummy `[user, assistant]` pair so the chat template
        emits NO system/tool header and NO leading `<bos>`, slices right after
        the dummy assistant's turn-end sentinel (preserving any inter-turn
        newline before the forked `user` message), and encodes with
        `add_special_tokens=False`.
        """
        model_config = self.model_config
        tokenizer = self.get_tokenizer()
        dummy: list[ConversationMessage] = [
            {"role": "user", "content": "_"},
            {"role": "assistant", "content": "_"},
        ]
        clean_kw = {
            k: v
            for k, v in chat_template_kwargs.items()
            if k
            not in (
                "tools",
                "tokenize",
                "add_generation_prompt",
                "continue_final_message",
            )
        }
        d_txt = safe_apply_chat_template(
            model_config,
            tokenizer,
            dummy,
            tokenize=False,
            add_generation_prompt=False,
            continue_final_message=False,
            **clean_kw,
        )
        c_txt = safe_apply_chat_template(
            model_config,
            tokenizer,
            dummy + list(conversation),
            tokenize=False,
            add_generation_prompt=chat_template_kwargs.get(
                "add_generation_prompt", True
            ),
            continue_final_message=chat_template_kwargs.get(
                "continue_final_message", False
            ),
            **clean_kw,
        )
        assert isinstance(d_txt, str) and isinstance(c_txt, str)
        d_trimmed = d_txt.rstrip("\r\n")
        if c_txt.startswith(d_trimmed):
            cut = len(d_trimmed)
        else:
            # Safe LCP fallback if template alters dummy trailing formatting
            n = min(len(d_trimmed), len(c_txt))
            cut = 0
            while cut < n and d_trimmed[cut] == c_txt[cut]:
                cut += 1
        suffix_txt = c_txt[cut:]
        return list(tokenizer.encode(suffix_txt, add_special_tokens=False))

    def render_hf_chat_meta(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
        *,
        prompt_token_ids: list[int] | None = None,
        prompt_text: str | None = None,
        parsed_conversation: list[ConversationMessage] | None = None,
        need_offsets_for: set[int] | None = None,
        prev_cache: dict[str, Any] | None = None,
    ) -> tuple[list[int], dict[str, Any], dict[str, Any]] | None:
        """Render generic HF chat messages with per-message token boundaries
        and birth-time character offset mappings for `role == 'tool'` messages.

        Uses incremental prefix + in-place compaction caching (`prev_cache`) and
        reuses vLLM's already-rendered `prompt_text` / `parsed_conversation` so
        steady-state and compaction turns perform ZERO extra full-history Jinja2
        renders (<1 ms total).
        """
        if not messages:
            return None
        model_config = self.model_config
        tokenizer = self.get_tokenizer()
        raw_hf = getattr(tokenizer, "tokenizer", tokenizer)

        ct_kwargs = dict(params.get_apply_chat_template_kwargs())
        ct_kwargs.pop("_kv_fork_suffix_only", None)
        ct_kwargs.pop("_kv_fork_reasoning_effort", None)
        ct_kwargs["tokenize"] = False

        if parsed_conversation is not None and len(parsed_conversation) == len(messages):
            conversation = parsed_conversation
        else:
            conversation, _, _ = parse_chat_messages(
                messages,
                model_config,
                content_format=self._resolve_content_format(params),
                media_io_kwargs=params.media_io_kwargs,
                mm_processor_kwargs=params.mm_processor_kwargs,
            )

        if isinstance(prompt_text, str) and prompt_text:
            full_txt = prompt_text
        else:
            full_txt = safe_apply_chat_template(
                model_config,
                tokenizer,
                conversation,
                **ct_kwargs,
            )
            if not isinstance(full_txt, str):
                return None

        if prompt_token_ids is not None:
            full_ids = list(prompt_token_ids)
        else:
            full_ids = list(tokenizer.encode(full_txt, add_special_tokens=False))

        n_msgs = len(conversation)
        roles = [str(m.get("role", "")) for m in conversation]

        # Check incremental cache hit:
        #   Fast path A (append-only): full_txt starts with prev_cache["full_txt"].
        #   Fast path B (in-place compaction): older tool message(s) were edited
        #   in place while keeping the same wrapper; match every k < prev_n in
        #   O(N) string scans with 0 Jinja2 re-renders.
        reuse_n = 0
        char_reuse_n = 0
        char_ends: list[int] = []
        tok_ends: list[int] = []
        unchanged_prev: list[bool] = []
        prev_full_ids: list[int] | None = None
        prev_tok_ends_ref: list[int] | None = None

        if (
            prev_cache is not None
            and isinstance(prev_cache.get("full_txt"), str)
            and prev_cache.get("roles")
            and len(prev_cache["roles"]) <= n_msgs
            and roles[: len(prev_cache["roles"])] == prev_cache["roles"]
            and len(prev_cache["tok_ends"]) == len(prev_cache["roles"])
            and len(prev_cache["char_ends"]) == len(prev_cache["roles"])
        ):
            prev_n = len(prev_cache["roles"])
            prev_full_txt = prev_cache["full_txt"]
            prev_char_ends = prev_cache["char_ends"]
            prev_tok_ends_ref = prev_cache["tok_ends"]
            prev_full_ids = prev_cache.get("full_ids")
            if (
                full_txt.startswith(prev_full_txt)
                and prev_tok_ends_ref[-1] <= len(full_ids)
            ):
                # Char boundaries [0..prev_n) are 100% exact whenever full_txt starts
                # with prev_full_txt (even if the final char merges across BPE boundary,
                # e.g. Qwen3.8 '\n' + '\n' -> '\n\n').
                char_reuse_n = prev_n
                char_ends = list(prev_char_ends)
                unchanged_prev = [True] * prev_n
                prev_tok_end = prev_tok_ends_ref[-1]
                prev_tail_ids = prev_cache.get("tail_ids") or []
                if (
                    not prev_tail_ids
                    or full_ids[max(0, prev_tok_end - len(prev_tail_ids)) : prev_tok_end]
                    == prev_tail_ids
                ):
                    reuse_n = prev_n
                    tok_ends = list(prev_tok_ends_ref)
                elif prev_n >= 2 and prev_full_ids is not None:
                    p_tok_end_m1 = prev_tok_ends_ref[prev_n - 2]
                    if (
                        p_tok_end_m1 <= len(full_ids)
                        and full_ids[:p_tok_end_m1] == prev_full_ids[:p_tok_end_m1]
                    ):
                        reuse_n = prev_n - 1
                        tok_ends = list(prev_tok_ends_ref[: prev_n - 1])
            else:
                # Fast path B: O(N) prefix/compaction scan. Keep the longest
                # matched prefix [0 .. char_reuse_n) even if the final cached
                # message (prev_n - 1) differs at its trailing generation prompt.
                prev_wrappers = prev_cache.get("tool_wrappers") or {}
                pos = 0
                cand_char_ends: list[int] = []
                cand_unchanged: list[bool] = []
                for k in range(prev_n):
                    p_cs = 0 if k == 0 else prev_char_ends[k - 1]
                    p_ce = prev_char_ends[k]
                    p_len = p_ce - p_cs
                    if p_len == 0:
                        cand_char_ends.append(pos)
                        cand_unchanged.append(True)
                        continue
                    prev_slice = prev_full_txt[p_cs:p_ce]
                    if full_txt.startswith(prev_slice, pos):
                        pos += p_len
                        cand_char_ends.append(pos)
                        cand_unchanged.append(True)
                        continue
                    raw_c = messages[k].get("content") if k < len(messages) else None
                    wrap = prev_wrappers.get(k)
                    if (
                        roles[k] == "tool"
                        and wrap is not None
                        and isinstance(raw_c, str)
                    ):
                        expected = wrap[0] + raw_c + wrap[1]
                        if full_txt.startswith(expected, pos):
                            pos += len(expected)
                            cand_char_ends.append(pos)
                            cand_unchanged.append(False)
                            continue
                    # For the previous final message (k == prev_n - 1, role == tool/user
                    # followed by a newly appended assistant), prev_slice WAS rendered
                    # with add_generation_prompt=True — so its LCP with full_txt[pos:]
                    # is mathematically identical to safe_apply_chat_template(conv[:k+1], agp=True)!
                    if (
                        k == prev_n - 1
                        and k + 1 < n_msgs
                        and roles[k] in ("tool", "user")
                        and roles[k + 1] == "assistant"
                        and ct_kwargs.get("add_generation_prompt", False)
                        and not ct_kwargs.get("continue_final_message", False)
                    ):
                        src_slice = prev_slice
                        if (
                            roles[k] == "tool"
                            and wrap is not None
                            and isinstance(raw_c, str)
                            and not full_txt.startswith(wrap[0] + raw_c, pos)
                        ):
                            src_slice = ""
                        elif (
                            roles[k] == "tool"
                            and wrap is not None
                            and isinstance(raw_c, str)
                            and prev_slice != (wrap[0] + raw_c + wrap[1])
                        ):
                            src_slice = wrap[0] + raw_c + wrap[1]
                        if src_slice:
                            lim = min(len(src_slice), len(full_txt) - pos)
                            lcp_n = 0
                            while lcp_n < lim and src_slice[lcp_n] == full_txt[pos + lcp_n]:
                                lcp_n += 1
                            if lcp_n > 0:
                                pos += lcp_n
                                cand_char_ends.append(pos)
                                cand_unchanged.append(False)
                                continue
                    break
                if cand_char_ends and pos <= len(full_txt):
                    char_reuse_n = len(cand_char_ends)
                    char_ends = cand_char_ends
                    unchanged_prev = cand_unchanged
                    # Pure append prefix (all matched messages unchanged): skip token loop too
                    if all(cand_unchanged):
                        p_tok_end = prev_tok_ends_ref[char_reuse_n - 1]
                        if (
                            prev_full_ids is not None
                            and p_tok_end <= len(full_ids)
                            and full_ids[:p_tok_end] == prev_full_ids[:p_tok_end]
                        ):
                            reuse_n = char_reuse_n
                            tok_ends = list(prev_tok_ends_ref[:char_reuse_n])

        # Compute char boundaries for remaining messages [char_reuse_n .. n_msgs - 1]
        known_tool_pre: str | None = None
        if prev_cache is not None:
            pw = prev_cache.get("tool_wrappers") or {}
            for wk in reversed(list(pw.keys())):
                w_pre = pw[wk][0]
                if w_pre:
                    known_tool_pre = w_pre
                    break

        for k in range(char_reuse_n, n_msgs):
            if k == n_msgs - 1:
                char_ends.append(len(full_txt))
                continue
            role_k = roles[k]
            next_role = roles[k + 1]
            prev_c = char_ends[-1] if char_ends else 0

            # O(1) zero-Jinja2 boundary for newly appended `assistant` (k = n_msgs - 2)
            # followed by final `tool` (n_msgs - 1): locate `known_tool_pre + next_raw`
            # from the end of full_txt.
            if (
                k == n_msgs - 2
                and next_role == "tool"
                and known_tool_pre is not None
            ):
                next_raw = messages[k + 1].get("content") if (k + 1) < len(messages) else None
                if isinstance(next_raw, str):
                    needle = known_tool_pre + next_raw
                    found = full_txt.rfind(needle, prev_c)
                    if found >= prev_c:
                        char_ends.append(found)
                        continue

            agp = role_k in ("user", "tool") and next_role == "assistant"
            sub_kw = dict(ct_kwargs)
            sub_kw["add_generation_prompt"] = agp
            sub_kw["continue_final_message"] = False
            try:
                sub_txt = safe_apply_chat_template(
                    model_config,
                    tokenizer,
                    conversation[: k + 1],
                    **sub_kw,
                )
            except Exception:
                # Some HF templates (e.g. Qwen3.5/3.8) reject a standalone leading
                # system-only prefix ("No user query found in messages."). Merge
                # leading non-tool prefix into the next message boundary cleanly.
                if role_k != "tool":
                    char_ends.append(prev_c)
                    continue
                return None
            if not isinstance(sub_txt, str):
                return None
            if full_txt.startswith(sub_txt):
                c_end = len(sub_txt)
            else:
                # LCP fallback for templates with trailing separator differences
                lim = min(len(sub_txt), len(full_txt))
                c_end = 0
                while c_end < lim and sub_txt[c_end] == full_txt[c_end]:
                    c_end += 1
            if c_end < prev_c:
                c_end = prev_c
            char_ends.append(c_end)

        # Map char slices -> token slices + optional tool char_spans
        msgs_meta: list[dict[str, Any]] = []
        for k in range(reuse_n):
            t_s = 0 if k == 0 else tok_ends[k - 1]
            t_e = tok_ends[k]
            msgs_meta.append(
                {
                    "msg_idx": k,
                    "role": roles[k],
                    "start": t_s,
                    "end": t_e,
                    "char_spans": None,
                }
            )

        need_full_offset_fallback = False
        cur_tok = tok_ends[-1] if tok_ends else 0
        new_metas: list[dict[str, Any]] = []
        for k in range(reuse_n, n_msgs):
            c_s = 0 if k == 0 else char_ends[k - 1]
            c_e = char_ends[k]
            msg_txt = full_txt[c_s:c_e]
            raw_content = messages[k].get("content") if k < len(messages) else None
            want_offsets = (
                roles[k] == "tool"
                and need_offsets_for is not None
                and k in need_offsets_for
                and isinstance(raw_content, str)
                and raw_hf is not None
                and bool(getattr(raw_hf, "is_fast", False))
            )
            # Fast token-slice reuse for unchanged messages during compaction
            if (
                not want_offsets
                and k < len(unchanged_prev)
                and unchanged_prev[k]
                and prev_full_ids is not None
                and prev_tok_ends_ref is not None
            ):
                p_ts = 0 if k == 0 else prev_tok_ends_ref[k - 1]
                p_te = prev_tok_ends_ref[k]
                p_len = p_te - p_ts
                if (
                    cur_tok + p_len <= len(full_ids)
                    and full_ids[cur_tok : cur_tok + p_len] == prev_full_ids[p_ts:p_te]
                ):
                    t_s = cur_tok
                    t_e = cur_tok + p_len
                    tok_ends.append(t_e)
                    cur_tok = t_e
                    new_metas.append(
                        {
                            "msg_idx": k,
                            "role": roles[k],
                            "start": t_s,
                            "end": t_e,
                            "char_spans": None,
                        }
                    )
                    continue

            offsets = None
            if want_offsets:
                enc = raw_hf(
                    msg_txt,
                    add_special_tokens=False,
                    return_offsets_mapping=True,
                )
                slice_ids = list(enc["input_ids"])
                offsets = enc["offset_mapping"]
            else:
                slice_ids = list(
                    tokenizer.encode(msg_txt, add_special_tokens=False)
                )

            t_s = cur_tok
            t_e = cur_tok + len(slice_ids)
            if t_e > len(full_ids) or full_ids[t_s:t_e] != slice_ids:
                need_full_offset_fallback = True
                break

            char_spans: list[list[int] | None] | None = None
            if want_offsets and offsets is not None and isinstance(raw_content, str):
                cpos = msg_txt.find(raw_content)
                if cpos >= 0:
                    cend = cpos + len(raw_content)
                    char_spans = [
                        [int(o0 - cpos), int(o1 - cpos)]
                        if (o0 >= cpos and o1 <= cend and o0 < o1)
                        else None
                        for (o0, o1) in offsets
                    ]

            tok_ends.append(t_e)
            cur_tok = t_e
            new_metas.append(
                {
                    "msg_idx": k,
                    "role": roles[k],
                    "start": t_s,
                    "end": t_e,
                    "char_spans": char_spans,
                }
            )

        if need_full_offset_fallback or cur_tok != len(full_ids):
            # Fallback: tokenize full_txt once with offset_mapping so even
            # cross-boundary BPE merges stay 100% aligned with full_ids.
            if raw_hf is None or not bool(getattr(raw_hf, "is_fast", False)):
                return None
            full_enc = raw_hf(
                full_txt,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            enc_ids = list(full_enc["input_ids"])
            if enc_ids != full_ids:
                return None
            full_offsets = full_enc["offset_mapping"]
            n_toks = len(full_ids)
            tok_ends = []
            msgs_meta = []
            tok_cursor = 0
            for k in range(n_msgs):
                c_s = 0 if k == 0 else char_ends[k - 1]
                c_e = char_ends[k]
                t_s = tok_cursor
                if k == n_msgs - 1:
                    t_e = n_toks
                else:
                    while tok_cursor < n_toks and full_offsets[tok_cursor][1] <= c_e:
                        tok_cursor += 1
                    t_e = tok_cursor
                tok_ends.append(t_e)

                char_spans = None
                raw_content = messages[k].get("content") if k < len(messages) else None
                if (
                    roles[k] == "tool"
                    and need_offsets_for is not None
                    and k in need_offsets_for
                    and isinstance(raw_content, str)
                ):
                    msg_txt = full_txt[c_s:c_e]
                    cpos = msg_txt.find(raw_content)
                    if cpos >= 0:
                        abs_s = c_s + cpos
                        abs_e = abs_s + len(raw_content)
                        char_spans = [
                            [int(o0 - abs_s), int(o1 - abs_s)]
                            if (o0 >= abs_s and o1 <= abs_e and o0 < o1)
                            else None
                            for (o0, o1) in full_offsets[t_s:t_e]
                        ]
                msgs_meta.append(
                    {
                        "msg_idx": k,
                        "role": roles[k],
                        "start": t_s,
                        "end": t_e,
                        "char_spans": char_spans,
                    }
                )
        else:
            msgs_meta.extend(new_metas)

        if not tok_ends or tok_ends[-1] != len(full_ids):
            return None

        # Cache per-tool wrapper (prefix, suffix) around raw content so future
        # in-place compaction turns locate edited tool boundaries in O(1).
        tool_wrappers: dict[int, tuple[str, str]] = (
            dict(prev_cache.get("tool_wrappers") or {})
            if prev_cache is not None and char_reuse_n > 0
            else {}
        )
        for k in range(n_msgs):
            if k < char_reuse_n and (k < len(unchanged_prev) and unchanged_prev[k]):
                continue
            if k < reuse_n:
                continue
            if roles[k] == "tool" and k < len(messages):
                raw_c = messages[k].get("content")
                if isinstance(raw_c, str):
                    c_s = 0 if k == 0 else char_ends[k - 1]
                    c_e = char_ends[k]
                    msg_txt = full_txt[c_s:c_e]
                    cpos = msg_txt.find(raw_c)
                    if cpos >= 0:
                        tool_wrappers[k] = (
                            msg_txt[:cpos],
                            msg_txt[cpos + len(raw_c) :],
                        )

        new_cache = {
            "full_txt": full_txt,
            "full_ids": full_ids,
            "roles": roles,
            "char_ends": char_ends,
            "tok_ends": tok_ends,
            "tail_ids": full_ids[max(0, len(full_ids) - 16) :],
            "tool_wrappers": tool_wrappers,
        }
        return full_ids, {"messages": msgs_meta}, new_cache

    @override
    def _process_tokens(
        self,
        prompt: TokensPrompt,
        *,
        skip_mm_cache: bool = False,
    ) -> TokensInput | MultiModalInput:
        """Pre-expand `prompt_embeds` sentinels before delegating to the MM
        processor, then attach `prompt_embeds` modality data to the result.

        Mixed mode only: the `_prompt_embeds` stash is set by
        `render_messages` when `prompt_embeds` co-exist with other MM data
        (images, audio, …).  We expand each 1-token sentinel to an N-token
        span *before* calling `super()._process_tokens()` so the MM
        processor records all placeholder offsets in the final (post-expansion)
        coordinate space, no offset shifting needed afterwards.
        """
        prompt_embeds_info = cast(dict, prompt).pop("_prompt_embeds", None)
        if prompt_embeds_info is None:
            return super()._process_tokens(prompt, skip_mm_cache=skip_mm_cache)

        tensors, placeholder_token_id = prompt_embeds_info
        mm_updates = _build_prompt_embeds_updates(tensors, placeholder_token_id)
        cast(dict, prompt)["prompt_token_ids"] = _expand_prompt_embeds_placeholders(
            list(prompt["prompt_token_ids"]), mm_updates
        )
        engine_input = super()._process_tokens(prompt, skip_mm_cache=skip_mm_cache)
        self._apply_prompt_embeds_to_engine_input(
            cast(MultiModalInput, engine_input),
            tensors,
            mm_updates,
        )

        return engine_input

    @override
    async def _process_tokens_async(
        self,
        prompt: TokensPrompt,
        *,
        skip_mm_cache: bool = False,
    ) -> TokensInput | MultiModalInput:
        """Async equivalent of `_process_tokens`."""
        prompt_embeds_info = cast(dict, prompt).pop("_prompt_embeds", None)
        if prompt_embeds_info is None:
            return await super()._process_tokens_async(
                prompt, skip_mm_cache=skip_mm_cache
            )

        tensors, placeholder_token_id = prompt_embeds_info
        mm_updates = _build_prompt_embeds_updates(tensors, placeholder_token_id)
        cast(dict, prompt)["prompt_token_ids"] = _expand_prompt_embeds_placeholders(
            list(prompt["prompt_token_ids"]), mm_updates
        )
        engine_input = await super()._process_tokens_async(
            prompt, skip_mm_cache=skip_mm_cache
        )
        self._apply_prompt_embeds_to_engine_input(
            cast(MultiModalInput, engine_input),
            tensors,
            mm_updates,
        )

        return engine_input

    @staticmethod
    def _apply_prompt_embeds_to_prompt(
        prompt: DictPrompt,
        prompt_embeds_tensors: list[torch.Tensor],
        placeholder_token_id: int,
    ) -> None:
        """Mutate `prompt` from `TokensPrompt` to `EmbedsPrompt` shape.

        Pure `prompt_embeds` path only (no other MM modalities).  Expands
        each `<prompt_embeds>` sentinel token into an N-token span and builds
        the full-length `prompt_embeds` tensor + `prompt_is_token_ids` mask
        that the engine's `enable_prompt_embeds` worker branch consumes.
        """
        token_ids = cast(list[int] | None, prompt.get("prompt_token_ids"))
        if token_ids is None:
            raise RuntimeError(_MISSING_PROMPT_TOKEN_IDS_ERROR)

        embeds_orig_positions: list[int] = [
            i for i, tok in enumerate(token_ids) if tok == placeholder_token_id
        ]
        if len(embeds_orig_positions) != len(prompt_embeds_tensors):
            raise ValueError(
                f"Expected {len(prompt_embeds_tensors)} prompt_embeds "
                f"placeholder tokens in the rendered prompt, found "
                f"{len(embeds_orig_positions)}."
            )

        mm_updates = _build_prompt_embeds_updates(
            prompt_embeds_tensors, placeholder_token_id
        )
        expanded = _expand_prompt_embeds_placeholders(token_ids, mm_updates)
        positions = _build_prompt_embeds_positions(
            expanded, len(prompt_embeds_tensors), mm_updates
        )

        embeds_prompt = cast(EmbedsPrompt, prompt)
        embeds_prompt["prompt_token_ids"] = expanded
        full_embeds, is_token_ids_mask = _build_mixed_prompt_embeds(
            expanded, prompt_embeds_tensors, positions
        )
        embeds_prompt["prompt_embeds"] = full_embeds
        embeds_prompt["prompt_is_token_ids"] = is_token_ids_mask

    def _apply_prompt_embeds_to_engine_input(
        self,
        engine_input: MultiModalInput,
        prompt_embeds_tensors: list[torch.Tensor],
        mm_updates: MultiModalPromptUpdates,
    ) -> None:
        """Augment `engine_input` in-place with a `prompt_embeds` modality.

        Mixed mode: called after `_process_multimodal` has already run on the
        pre-expanded token IDs (expansion was done in `_process_tokens` before
        calling `super()`).  Locates the already-expanded `prompt_embeds` spans
        and adds `prompt_embeds` entries to `mm_kwargs`, `mm_hashes`, and
        `mm_placeholders`.
        """
        # token_ids already contain the pre-expanded N-token spans.
        token_ids = list(engine_input["prompt_token_ids"])

        positions = _build_prompt_embeds_positions(
            token_ids, len(prompt_embeds_tensors), mm_updates
        )

        pe_kwargs_items: list[MultiModalKwargsItem] = []
        pe_hashes: list[str] = []
        pe_placeholders: list[PlaceholderRange] = []
        mm_config = self.model_config.get_multimodal_config()
        for tensor, (start, length) in zip(
            prompt_embeds_tensors, positions, strict=True
        ):
            token_ids[start : start + length] = [0] * length
            pe_kwargs_items.append(
                MultiModalKwargsItem(
                    {
                        "embedding": MultiModalFieldElem(
                            data=tensor,
                            field=MultiModalSharedField(batch_size=1),
                        )
                    }
                )
            )
            pe_hashes.append(
                MultiModalHasher.hash_kwargs(
                    mm_config.mm_hasher_algorithm, prompt_embeds=tensor
                )
            )
            # `is_embed=None` matches the existing image_embeds-style
            # "no encoder, just splice the tensor directly" semantics.
            pe_placeholders.append(
                PlaceholderRange(offset=start, length=length, is_embed=None)
            )

        engine_input["prompt_token_ids"] = token_ids
        cast(
            MultiModalKwargsItems[MultiModalKwargsItem | None],
            engine_input["mm_kwargs"],
        )["prompt_embeds"] = pe_kwargs_items
        engine_input["mm_hashes"] = {
            **engine_input["mm_hashes"],
            "prompt_embeds": pe_hashes,
        }
        cast(dict, engine_input["mm_placeholders"])["prompt_embeds"] = pe_placeholders
