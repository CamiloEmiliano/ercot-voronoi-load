"""Provider-neutral candidate generation for ADR-00014 behavior datasets."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import math
import re
from typing import Protocol

from bayes_demand_fcst.eda.contracts import JSONValue, JsonContract

from .compiler import CompiledDecisionState, RenderedDecisionPrompt
from ..benchmark.contracts import BenchmarkSplit

GENERATOR_SCHEMA_VERSION = 1
IDENTITY_ID_PATTERN = re.compile(r"generator_identity_[0-9a-f]{16}")
REQUEST_ID_PATTERN = re.compile(r"generator_request_[0-9a-f]{16}")
MANIFEST_ID_PATTERN = re.compile(r"generator_manifest_[0-9a-f]{16}")
OUTPUT_ID_PATTERN = re.compile(r"generator_output_[0-9a-f]{16}")
CANDIDATE_ID_PATTERN = re.compile(r"candidate_[0-9a-f]{16}")
TRAJECTORY_ID_PATTERN = re.compile(r"candidate_trajectory_[0-9a-f]{16}")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


class GeneratorError(ValueError):
    """A provider or generation request violates immutable manifest policy."""


class CandidateGenerationStatus(StrEnum):
    UNVALIDATED_CANDIDATE = "unvalidated_candidate"


@dataclass(frozen=True, slots=True)
class GeneratorIdentity(JsonContract):
    """Immutable provider, model, checkpoint, and prompt identity."""

    schema_version: int
    identity_id: str
    provider_id: str
    model_id: str
    model_revision: str
    prompt_id: str
    prompt_version: str

    @classmethod
    def create(
        cls,
        *,
        provider_id: str,
        model_id: str,
        model_revision: str,
        prompt_id: str,
        prompt_version: str,
    ) -> GeneratorIdentity:
        canonical = {
            "provider_id": provider_id,
            "model_id": model_id,
            "model_revision": model_revision,
            "prompt_id": prompt_id,
            "prompt_version": prompt_version,
        }
        return cls(
            schema_version=GENERATOR_SCHEMA_VERSION,
            identity_id=f"generator_identity_{_sha256(canonical)[:16]}",
            **canonical,
        )

    def __post_init__(self) -> None:
        if self.schema_version != GENERATOR_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {GENERATOR_SCHEMA_VERSION}")
        if IDENTITY_ID_PATTERN.fullmatch(self.identity_id) is None:
            raise ValueError("identity_id must be a stable generator identity ID")
        for field, value in (
            ("provider_id", self.provider_id),
            ("model_id", self.model_id),
            ("model_revision", self.model_revision),
            ("prompt_id", self.prompt_id),
            ("prompt_version", self.prompt_version),
        ):
            _require_nonempty(value, field)
        expected_id = _sha256(
            {
                "provider_id": self.provider_id,
                "model_id": self.model_id,
                "model_revision": self.model_revision,
                "prompt_id": self.prompt_id,
                "prompt_version": self.prompt_version,
            }
        )
        if self.identity_id != f"generator_identity_{expected_id[:16]}":
            raise ValueError("identity_id does not match generator identity inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class GeneratorDecodingConfig(JsonContract):
    """Frozen deterministic decoding controls for one provider request."""

    temperature: float
    top_p: float
    max_output_tokens: int
    seed: int
    stop_sequences: tuple[str, ...]

    def __post_init__(self) -> None:
        if not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be finite and between 0 and 2")
        if not math.isfinite(self.top_p) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be finite and in (0, 1]")
        if type(self.max_output_tokens) is not int or self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if len(set(self.stop_sequences)) != len(self.stop_sequences):
            raise ValueError("stop_sequences cannot contain duplicates")
        if any(not isinstance(value, str) or not value for value in self.stop_sequences):
            raise ValueError("stop_sequences cannot contain empty values")
        self.to_dict()

    @property
    def config_sha256(self) -> str:
        return _sha256(self.to_dict())


@dataclass(frozen=True, slots=True)
class GeneratorRequest(JsonContract):
    """One frozen provider request linked to a compiled state and prompt."""

    schema_version: int
    request_id: str
    manifest_id: str
    state: CompiledDecisionState
    rendered_prompt: RenderedDecisionPrompt
    identity: GeneratorIdentity
    decoding: GeneratorDecodingConfig

    def __post_init__(self) -> None:
        if self.schema_version != GENERATOR_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {GENERATOR_SCHEMA_VERSION}")
        if REQUEST_ID_PATTERN.fullmatch(self.request_id) is None:
            raise ValueError("request_id must be a stable generator request ID")
        if MANIFEST_ID_PATTERN.fullmatch(self.manifest_id) is None:
            raise ValueError("manifest_id must be a stable generator manifest ID")
        if not isinstance(self.state, CompiledDecisionState):
            raise TypeError("state must be a CompiledDecisionState")
        if not isinstance(self.rendered_prompt, RenderedDecisionPrompt):
            raise TypeError("rendered_prompt must be a RenderedDecisionPrompt")
        if not isinstance(self.identity, GeneratorIdentity):
            raise TypeError("identity must be a GeneratorIdentity")
        if not isinstance(self.decoding, GeneratorDecodingConfig):
            raise TypeError("decoding must be a GeneratorDecodingConfig")
        if self.rendered_prompt.compiled_id != self.state.compiled_id:
            raise GeneratorError("Rendered prompt state does not match compiled state")
        if self.rendered_prompt.state_sha256 != self.state.state_sha256:
            raise GeneratorError("Rendered prompt state hash does not match compiled state")
        canonical = _request_payload(
            state=self.state,
            rendered_prompt=self.rendered_prompt,
            identity=self.identity,
            decoding=self.decoding,
        )
        manifest_hash = _sha256(canonical)
        expected_manifest_id = f"generator_manifest_{manifest_hash[:16]}"
        if self.manifest_id != expected_manifest_id:
            raise ValueError("manifest_id does not match immutable generator inputs")
        expected_request_id = _sha256(
            {"manifest_id": self.manifest_id, "manifest_sha256": manifest_hash}
        )
        if self.request_id != f"generator_request_{expected_request_id[:16]}":
            raise ValueError("request_id does not match immutable generator manifest")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class GeneratorProviderOutput(JsonContract):
    """Provider-produced candidate content plus explicit resource measurements."""

    schema_version: int
    output_id: str
    request_id: str
    provider_id: str
    model_id: str
    model_revision: str
    decoding_sha256: str
    question: str
    response: dict[str, JSONValue]
    rationale: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    output_sha256: str

    @classmethod
    def create(
        cls,
        *,
        request_id: str,
        provider_id: str,
        model_id: str,
        model_revision: str,
        decoding_sha256: str,
        question: str,
        response: dict[str, JSONValue],
        rationale: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
    ) -> GeneratorProviderOutput:
        content_payload = {
            "question": question,
            "response": response,
            "rationale": rationale,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": latency_ms,
        }
        output_sha256 = _sha256(content_payload)
        output_id_seed = {
            "request_id": request_id,
            "provider_id": provider_id,
            "model_id": model_id,
            "model_revision": model_revision,
            "decoding_sha256": decoding_sha256,
            "output_sha256": output_sha256,
        }
        return cls(
            schema_version=GENERATOR_SCHEMA_VERSION,
            output_id=f"generator_output_{_sha256(output_id_seed)[:16]}",
            request_id=request_id,
            provider_id=provider_id,
            model_id=model_id,
            model_revision=model_revision,
            decoding_sha256=decoding_sha256,
            question=question,
            response=response,
            rationale=rationale,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            output_sha256=output_sha256,
        )

    def __post_init__(self) -> None:
        if self.schema_version != GENERATOR_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {GENERATOR_SCHEMA_VERSION}")
        if OUTPUT_ID_PATTERN.fullmatch(self.output_id) is None:
            raise ValueError("output_id must be a stable generator output ID")
        if REQUEST_ID_PATTERN.fullmatch(self.request_id) is None:
            raise ValueError("request_id must be a stable generator request ID")
        for field, value in (
            ("provider_id", self.provider_id),
            ("model_id", self.model_id),
            ("model_revision", self.model_revision),
            ("question", self.question),
            ("rationale", self.rationale),
        ):
            _require_nonempty(value, field)
        _require_sha256(self.decoding_sha256, "decoding_sha256")
        if not isinstance(self.response, dict) or not self.response:
            raise ValueError("response must be a non-empty JSON object")
        if type(self.input_tokens) is not int or self.input_tokens < 0:
            raise ValueError("input_tokens must be a non-negative integer")
        if type(self.output_tokens) is not int or self.output_tokens < 0:
            raise ValueError("output_tokens must be a non-negative integer")
        if not math.isfinite(self.latency_ms) or self.latency_ms < 0:
            raise ValueError("latency_ms must be finite and non-negative")
        _require_sha256(self.output_sha256, "output_sha256")
        expected_output_sha256 = _sha256(_provider_content_payload(self))
        if self.output_sha256 != expected_output_sha256:
            raise ValueError("output_sha256 does not match candidate content")
        expected_output_id = _sha256(
            {
                "request_id": self.request_id,
                "provider_id": self.provider_id,
                "model_id": self.model_id,
                "model_revision": self.model_revision,
                "decoding_sha256": self.decoding_sha256,
                "output_sha256": self.output_sha256,
            }
        )
        if self.output_id != f"generator_output_{expected_output_id[:16]}":
            raise ValueError("output_id does not match provider output inputs")
        self.to_dict()


@dataclass(frozen=True, slots=True)
class CandidateTrajectory(JsonContract):
    """Immutable trace linking one candidate to prompt, model, and source state."""

    schema_version: int
    trajectory_id: str
    request_id: str
    manifest_id: str
    source_scenario_id: str
    structural_group_id: str
    split: BenchmarkSplit
    compiled_id: str
    state_sha256: str
    rendered_prompt_id: str
    prompt_sha256: str
    provider_id: str
    model_id: str
    model_revision: str
    decoding_sha256: str
    provider_output_id: str
    provider_output_sha256: str
    candidate_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != GENERATOR_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {GENERATOR_SCHEMA_VERSION}")
        if TRAJECTORY_ID_PATTERN.fullmatch(self.trajectory_id) is None:
            raise ValueError("trajectory_id must be a stable candidate trajectory ID")
        if not isinstance(self.split, BenchmarkSplit):
            raise TypeError("split must be a BenchmarkSplit")
        for field, value in (
            ("state_sha256", self.state_sha256),
            ("prompt_sha256", self.prompt_sha256),
            ("decoding_sha256", self.decoding_sha256),
            ("provider_output_sha256", self.provider_output_sha256),
            ("candidate_sha256", self.candidate_sha256),
        ):
            _require_sha256(value, field)
        expected_id = _sha256(self.to_dict_without_id())
        if self.trajectory_id != f"candidate_trajectory_{expected_id[:16]}":
            raise ValueError("trajectory_id does not match trajectory inputs")
        self.to_dict()

    def to_dict_without_id(self) -> dict[str, JSONValue]:
        payload = self.to_dict()
        payload.pop("trajectory_id")
        return payload


@dataclass(frozen=True, slots=True)
class GeneratedCandidate(JsonContract):
    """One provider draft explicitly separated from validation and acceptance."""

    schema_version: int
    candidate_id: str
    status: CandidateGenerationStatus
    trajectory: CandidateTrajectory
    output: GeneratorProviderOutput
    candidate_sha256: str

    def __post_init__(self) -> None:
        if self.schema_version != GENERATOR_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {GENERATOR_SCHEMA_VERSION}")
        if CANDIDATE_ID_PATTERN.fullmatch(self.candidate_id) is None:
            raise ValueError("candidate_id must be a stable candidate ID")
        if self.status is not CandidateGenerationStatus.UNVALIDATED_CANDIDATE:
            raise ValueError("generator output must remain an unvalidated candidate")
        if not isinstance(self.trajectory, CandidateTrajectory):
            raise TypeError("trajectory must be a CandidateTrajectory")
        if not isinstance(self.output, GeneratorProviderOutput):
            raise TypeError("output must be a GeneratorProviderOutput")
        _require_sha256(self.candidate_sha256, "candidate_sha256")
        expected_candidate_sha256 = _candidate_content_sha256(
            self.trajectory, self.output
        )
        if self.candidate_sha256 != expected_candidate_sha256:
            raise ValueError("candidate_sha256 does not match candidate content")
        if self.trajectory.candidate_sha256 != self.candidate_sha256:
            raise ValueError("trajectory candidate_sha256 must match candidate")
        if self.candidate_id != f"candidate_{self.candidate_sha256[:16]}":
            raise ValueError("candidate_id does not match candidate content")
        self.to_dict()


class CandidateGenerator(Protocol):
    """Transport-neutral provider boundary; no validation authority is exposed."""

    identity: GeneratorIdentity

    def generate(self, request: GeneratorRequest) -> GeneratorProviderOutput:
        """Return one unvalidated candidate for an immutable request."""


class DeterministicMockGenerator:
    """Network-free provider used to verify generation and manifest wiring."""

    def __init__(self, identity: GeneratorIdentity) -> None:
        if not isinstance(identity, GeneratorIdentity):
            raise TypeError("identity must be a GeneratorIdentity")
        self.identity = identity

    def generate(self, request: GeneratorRequest) -> GeneratorProviderOutput:
        if not isinstance(request, GeneratorRequest):
            raise TypeError("request must be a GeneratorRequest")
        user_content = request.rendered_prompt.messages[-1]["content"]
        if not isinstance(user_content, str):
            raise GeneratorError("Rendered prompt user content must be text")
        try:
            payload = json.loads(user_content)
        except json.JSONDecodeError as error:
            raise GeneratorError("Mock generator requires JSON prompt content") from error
        if not isinstance(payload, dict):
            raise GeneratorError("Mock generator requires an object prompt payload")
        authorization = payload.get("authorization")
        finding_ids = payload.get("active_finding_ids")
        checks = payload.get("available_checks")
        budgets = payload.get("budgets")
        if not isinstance(authorization, dict) or not isinstance(finding_ids, list):
            raise GeneratorError("Mock generator prompt is missing bounded evidence context")
        allowed = authorization.get("allowed_check_ids")
        if not isinstance(allowed, list):
            raise GeneratorError("Mock generator prompt is missing allowed checks")
        if not isinstance(checks, dict) or not isinstance(budgets, dict):
            raise GeneratorError("Mock generator prompt is missing check or budget context")
        check_id = str(allowed[0]) if allowed else None
        if check_id is not None and check_id not in checks:
            raise GeneratorError("Mock generator cannot select an unavailable check")
        terminal_state = (
            "continue" if _remaining_rounds(budgets) > 0 and check_id else "stop"
        )
        action = "select_check" if check_id else "interpret"
        response: dict[str, JSONValue] = {
            "action": action,
            "check_id": check_id,
            "finding_ids": finding_ids,
            "terminal_state": terminal_state,
            "requires_approval": bool(authorization.get("requires_approval")),
            "facts": [],
            "hypotheses": [],
            "risks": [],
        }
        question = payload.get("question")
        if not isinstance(question, str) or not question:
            raise GeneratorError("Mock generator prompt is missing a question")
        rationale = "Candidate drafted only from bounded prompt fields; not validated."
        return GeneratorProviderOutput.create(
            request_id=request.request_id,
            provider_id=self.identity.provider_id,
            model_id=self.identity.model_id,
            model_revision=self.identity.model_revision,
            decoding_sha256=request.decoding.config_sha256,
            question=question,
            response=response,
            rationale=rationale,
            input_tokens=len(request.rendered_prompt.rendered_text) // 4,
            output_tokens=len(_canonical_json(response)) // 4,
            latency_ms=0.0,
        )


def build_generator_request(
    *,
    state: CompiledDecisionState,
    rendered_prompt: RenderedDecisionPrompt,
    identity: GeneratorIdentity,
    decoding: GeneratorDecodingConfig,
) -> GeneratorRequest:
    """Freeze a provider request from compiled state, prompt, and decoding identity."""
    canonical = _request_payload(
        state=state,
        rendered_prompt=rendered_prompt,
        identity=identity,
        decoding=decoding,
    )
    manifest_hash = _sha256(canonical)
    manifest_id = f"generator_manifest_{manifest_hash[:16]}"
    request_hash = _sha256(
        {"manifest_id": manifest_id, "manifest_sha256": manifest_hash}
    )
    return GeneratorRequest(
        schema_version=GENERATOR_SCHEMA_VERSION,
        request_id=f"generator_request_{request_hash[:16]}",
        manifest_id=manifest_id,
        state=state,
        rendered_prompt=rendered_prompt,
        identity=identity,
        decoding=decoding,
    )


def generate_candidate(
    request: GeneratorRequest,
    provider: CandidateGenerator,
) -> GeneratedCandidate:
    """Run one provider and persist an explicitly unvalidated candidate trace."""
    if not isinstance(request, GeneratorRequest):
        raise TypeError("request must be a GeneratorRequest")
    try:
        provider_identity = provider.identity
    except AttributeError as error:
        raise GeneratorError("Provider must expose a GeneratorIdentity") from error
    if provider_identity != request.identity:
        raise GeneratorError("provider identity does not match generator request")
    try:
        output = provider.generate(request)
    except GeneratorError:
        raise
    except Exception as error:
        raise GeneratorError("Provider failed to generate a candidate") from error
    if not isinstance(output, GeneratorProviderOutput):
        raise GeneratorError("Provider must return GeneratorProviderOutput")
    if output.request_id != request.request_id:
        raise GeneratorError("provider output request does not match generator request")
    if output.provider_id != request.identity.provider_id:
        raise GeneratorError("provider output provider ID does not match request")
    if output.model_id != request.identity.model_id:
        raise GeneratorError("provider output model does not match request")
    if output.model_revision != request.identity.model_revision:
        raise GeneratorError("provider output model revision does not match request")
    if output.decoding_sha256 != request.decoding.config_sha256:
        raise GeneratorError("provider output decoding metadata does not match request")

    trajectory_seed = {
        "schema_version": GENERATOR_SCHEMA_VERSION,
        "request_id": request.request_id,
        "manifest_id": request.manifest_id,
        "source_scenario_id": request.state.source_scenario_id,
        "structural_group_id": request.state.structural_group_id,
        "split": request.state.split.value,
        "compiled_id": request.state.compiled_id,
        "state_sha256": request.state.state_sha256,
        "rendered_prompt_id": request.rendered_prompt.rendered_id,
        "prompt_sha256": request.rendered_prompt.prompt_sha256,
        "provider_id": output.provider_id,
        "model_id": output.model_id,
        "model_revision": output.model_revision,
        "decoding_sha256": output.decoding_sha256,
        "provider_output_id": output.output_id,
        "provider_output_sha256": output.output_sha256,
    }
    candidate_sha256 = _sha256(
        {"trajectory": trajectory_seed, "output": output.to_dict()}
    )
    trajectory = CandidateTrajectory(
        schema_version=GENERATOR_SCHEMA_VERSION,
        trajectory_id="candidate_trajectory_"
        + _sha256({**trajectory_seed, "candidate_sha256": candidate_sha256})[:16],
        request_id=request.request_id,
        manifest_id=request.manifest_id,
        source_scenario_id=request.state.source_scenario_id,
        structural_group_id=request.state.structural_group_id,
        split=request.state.split,
        compiled_id=request.state.compiled_id,
        state_sha256=request.state.state_sha256,
        rendered_prompt_id=request.rendered_prompt.rendered_id,
        prompt_sha256=request.rendered_prompt.prompt_sha256,
        provider_id=output.provider_id,
        model_id=output.model_id,
        model_revision=output.model_revision,
        decoding_sha256=output.decoding_sha256,
        provider_output_id=output.output_id,
        provider_output_sha256=output.output_sha256,
        candidate_sha256=candidate_sha256,
    )
    return GeneratedCandidate(
        schema_version=GENERATOR_SCHEMA_VERSION,
        candidate_id=f"candidate_{candidate_sha256[:16]}",
        status=CandidateGenerationStatus.UNVALIDATED_CANDIDATE,
        trajectory=trajectory,
        output=output,
        candidate_sha256=candidate_sha256,
    )


def _request_payload(
    *,
    state: CompiledDecisionState,
    rendered_prompt: RenderedDecisionPrompt,
    identity: GeneratorIdentity,
    decoding: GeneratorDecodingConfig,
) -> dict[str, JSONValue]:
    return {
        "compiled_id": state.compiled_id,
        "state_sha256": state.state_sha256,
        "rendered_prompt_id": rendered_prompt.rendered_id,
        "prompt_sha256": rendered_prompt.prompt_sha256,
        "formatter_id": rendered_prompt.formatter_id,
        "identity": identity.to_dict(),
        "decoding": decoding.to_dict(),
        "decoding_sha256": decoding.config_sha256,
    }


def _provider_content_payload(output: GeneratorProviderOutput) -> dict[str, JSONValue]:
    return {
        "question": output.question,
        "response": output.response,
        "rationale": output.rationale,
        "input_tokens": output.input_tokens,
        "output_tokens": output.output_tokens,
        "latency_ms": output.latency_ms,
    }


def _candidate_content_sha256(
    trajectory: CandidateTrajectory,
    output: GeneratorProviderOutput,
) -> str:
    trajectory_payload = trajectory.to_dict_without_id()
    trajectory_payload.pop("candidate_sha256")
    return _sha256({"trajectory": trajectory_payload, "output": output.to_dict()})


def _remaining_rounds(budgets: dict[str, JSONValue]) -> int:
    value = budgets.get("remaining_rounds")
    return value if type(value) is int and value > 0 else 0


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _require_nonempty(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} cannot be empty")


def _require_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")


def _sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()
