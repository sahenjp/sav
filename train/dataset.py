"""Decision-sample dataset compilation for candidate-logit training."""

from __future__ import annotations

import logging
import random
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal

from data.schema import DecisionSample, permute_choice_sample
from sav.layout import DecisionLayout
from sav.schema import SystemOneRequest

LOGGER = logging.getLogger(__name__)


@dataclass
class CompiledTrainingExample:
    """One compiled decision row plus optional order-permuted companion row."""

    sample_id: str
    slice: str
    kind: Literal["noul", "choice", "score"]
    input_ids: list[int]
    candidate_ids: list[int]
    hard_index: int | None
    teacher_probs: list[float] | None
    perm_input_ids: list[int] | None = None
    perm_candidate_ids: list[int] | None = None
    perm_indices: list[int] | None = None


def sample_to_request(
    sample: DecisionSample,
    *,
    layout: Literal["header", "decider"] = "header",
    repeat_mode: Literal["auto", "never", "always"] = "auto",
) -> SystemOneRequest:
    """Convert one training sample through the exact API request schema."""

    question: dict[str, Any] = {
        "type": sample.type,
        "instructions": sample.question,
    }
    if sample.criteria is not None:
        question["criteria"] = sample.criteria
    if sample.values is not None and sample.type == "score":
        question["values"] = sample.values
    return SystemOneRequest(
        state=sample.state,
        questions={"q": question},
        layout=layout,
        repeat_mode=repeat_mode,
    )


def hard_label_index(sample: DecisionSample, option_keys: list[str]) -> int | None:
    """Map a typed hard label to its positional candidate index."""

    label = sample.hard_label
    if label is None:
        return None

    if sample.type == "noul":
        if isinstance(label, bool):
            return int(label)
        if isinstance(label, int):
            if label in (0, 1):
                return label
            raise ValueError(f"{sample.id}: noul integer hard_label must be 0 or 1")
        if isinstance(label, str):
            folded = label.strip().casefold()
            if folded == "no":
                return 0
            if folded == "yes":
                return 1
        raise ValueError(f"{sample.id}: unsupported noul hard_label {label!r}")

    if isinstance(label, bool):
        raise TypeError(f"{sample.id}: boolean hard_label is only valid for noul samples")
    if isinstance(label, int):
        as_key = str(label)
        if as_key in option_keys:
            return option_keys.index(as_key)
        if 0 <= label < len(option_keys):
            return label
        raise ValueError(
            f"{sample.id}: hard_label index {label} is outside 0..{len(option_keys) - 1}"
        )
    if isinstance(label, str):
        if label in option_keys:
            return option_keys.index(label)
        folded = label.strip().casefold()
        for index, key in enumerate(option_keys):
            if key.casefold() == folded:
                return index
        try:
            numeric = int(label.strip())
        except ValueError as exc:
            raise ValueError(
                f"{sample.id}: hard_label {label!r} is neither an option key nor an index"
            ) from exc
        if 0 <= numeric < len(option_keys):
            return numeric
        raise ValueError(
            f"{sample.id}: hard_label index {numeric} is outside 0..{len(option_keys) - 1}"
        )
    raise ValueError(f"{sample.id}: unsupported hard_label type {type(label)!r}")


class DecisionTrainDataset:
    """Compile ``DecisionSample`` objects with the production ``DecisionLayout``.

    Choice rows can be re-permuted deterministically every training epoch. The
    permutation is intentionally performed online rather than materialized once so
    option order is not memorized as part of the prompt.
    """

    def __init__(
        self,
        samples: list[DecisionSample],
        tokenizer: Any,
        *,
        layout: Literal["header", "decider"] = "header",
        repeat_mode: Literal["auto", "never", "always"] = "auto",
        max_row_tokens: int = 32768,
        twice_max_tokens: int = 2048,
        permute_choices: bool = True,
        include_order_pair: bool = False,
        seed: int = 0,
    ):
        self.layout_name = layout
        self.repeat_mode = repeat_mode
        self.permute_choices = permute_choices
        self.include_order_pair = include_order_pair
        self.seed = seed
        self.epoch = 0
        self.layout_compiler = DecisionLayout(
            tokenizer,
            max_row_tokens=max_row_tokens,
            twice_max_tokens=twice_max_tokens,
        )

        self._samples: list[DecisionSample] = []
        self.examples: list[CompiledTrainingExample] = []
        self.skipped_overflow = 0
        for sample in samples:
            try:
                compiled = self._compile_sample(sample)
            except ValueError as exc:
                if "exceeding max_row_tokens" not in str(exc):
                    raise
                self.skipped_overflow += 1
                continue
            self._samples.append(sample)
            self.examples.append(compiled)
        if self.skipped_overflow:
            LOGGER.warning(
                "skipped %d training examples exceeding max_row_tokens=%d",
                self.skipped_overflow,
                max_row_tokens,
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __iter__(self) -> Iterator[CompiledTrainingExample]:
        for index in range(len(self)):
            yield self[index]

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = int(epoch)

    def _rng(self, purpose: str, index: int) -> random.Random:
        return random.Random(f"{self.seed}:{self.epoch}:{index}:{purpose}")

    def _compile_sample(self, sample: DecisionSample) -> CompiledTrainingExample:
        request = sample_to_request(
            sample,
            layout=self.layout_name,
            repeat_mode=self.repeat_mode,
        )
        rows, _meta = self.layout_compiler.compile_request(request)
        if len(rows) != 1:
            raise RuntimeError(f"{sample.id}: expected exactly one compiled row")
        row = rows[0]
        teacher_probs = list(sample.target_dist) if sample.target_dist is not None else None
        if teacher_probs is not None and len(teacher_probs) != len(row.candidate_ids):
            raise ValueError(
                f"{sample.id}: target_dist length {len(teacher_probs)} does not match "
                f"{len(row.candidate_ids)} candidates"
            )
        return CompiledTrainingExample(
            sample_id=sample.id,
            slice=sample.slice,
            kind=row.kind,
            input_ids=list(row.input_ids),
            candidate_ids=list(row.candidate_ids),
            hard_index=hard_label_index(sample, row.option_keys),
            teacher_probs=teacher_probs,
        )

    @staticmethod
    def _relative_permutation(base_perm: list[int], pair_perm: list[int]) -> list[int]:
        """Express ``pair_perm`` positions in base-position coordinates.

        ``permute_choice_sample`` uses ``new_options[j] = old_options[p[j]]``.
        The order-consistency loss needs, for every pair position, the base-row
        position of the same underlying option.
        """

        inverse_base = [0] * len(base_perm)
        for base_position, original_index in enumerate(base_perm):
            inverse_base[original_index] = base_position
        return [inverse_base[original_index] for original_index in pair_perm]

    def _materialize_choice(self, index: int) -> CompiledTrainingExample:
        original = self._samples[index]
        base_sample = original
        base_perm = list(range(len(self.examples[index].candidate_ids)))
        if self.permute_choices:
            base_sample, base_perm = permute_choice_sample(original, self._rng("base", index))
        compiled = self._compile_sample(base_sample)

        if not self.include_order_pair:
            return compiled

        pair_sample: DecisionSample | None = None
        pair_perm = list(base_perm)
        pair_rng = self._rng("pair", index)
        for _ in range(4):
            pair_sample, pair_perm = permute_choice_sample(original, pair_rng)
            if len(pair_perm) <= 1 or pair_perm != base_perm:
                break
        assert pair_sample is not None
        pair_compiled = self._compile_sample(pair_sample)
        compiled.perm_input_ids = pair_compiled.input_ids
        compiled.perm_candidate_ids = pair_compiled.candidate_ids
        compiled.perm_indices = self._relative_permutation(base_perm, pair_perm)
        return compiled

    def __getitem__(self, index: int) -> CompiledTrainingExample:
        example = self.examples[index]
        if example.kind == "choice" and (self.permute_choices or self.include_order_pair):
            return self._materialize_choice(index)
        return example
