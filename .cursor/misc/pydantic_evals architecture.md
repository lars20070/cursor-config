# Modern Python Library Architecture for Evaluation Frameworks

**Bottom Line:** The most successful Python evaluation frameworks in 2024-2025 separate metric **definition** from **implementation**, use registry patterns with decorator-based discovery, support multi-phase pipelines (per-case → aggregation → experiment-level), and leverage modern type system features (Protocols, ParamSpec, PEP 695 generics) to maintain API stability while enabling extensibility. This architecture enables frameworks like pytest, Great Expectations, and MLflow to scale from simple unit tests to complex ML evaluation pipelines.

This research synthesizes patterns from pytest, hypothesis, Great Expectations, Evidently, and MLflow to identify concrete architectural decisions that prevent technical debt while enabling sophisticated evaluation workflows. Modern frameworks increasingly adopt a three-tier separation: data models (pure structures), business logic (evaluation/aggregation), and presentation (rendering/reports). The shift toward Protocol-based interfaces over rigid inheritance, combined with decorator-based plugin registration, provides the flexibility needed for diverse evaluation scenarios while maintaining type safety.

## Architectural patterns for Python libraries

### Module organization and separation of concerns

**The three-tier pattern** dominates modern evaluation frameworks. Great Expectations exemplifies this with its Expectations layer (what to validate), Metrics layer (computation abstraction), and ExecutionEngine layer (backend-specific implementations). This separation allows adding new backends without touching business logic—a critical extensibility point.

```python
# Tier 1: Data Models (pure structures, serializable)
from pydantic import BaseModel
from typing import Optional

class EvaluationConfig(BaseModel):
    """Pure data - no business logic"""
    evaluator_type: str
    parameters: dict[str, Any]
    threshold: Optional[float] = None

# Tier 2: Business Logic (evaluation/computation)
class EvaluatorBase(Protocol):
    def evaluate(self, case: EvalCase) -> float: ...

class SemanticSimilarity:
    def __init__(self, config: EvaluationConfig):
        self.config = config
    
    def evaluate(self, case: EvalCase) -> float:
        return compute_similarity(case.output, case.expected)

# Tier 3: Presentation/Rendering (separate from computation)
class ReportRenderer:
    def render(self, results: EvaluationResults) -> str:
        return self._to_html(results)
```

Evidently takes a complementary approach with its **Descriptor/Metric/Report pattern**. Descriptors handle row-level evaluations, Metrics define calculations, and Reports orchestrate aggregation. This enables mixing case-level and dataset-level metrics seamlessly—critical for evaluation frameworks that need both precision (per-case scores) and recall (dataset-wide metrics like coverage or consistency).

**Directory structure best practices** from pytest reveal that convention-driven organization reduces cognitive load. The `conftest.py` pattern for shared fixtures, `_pytest/` for internals, and clear public API boundaries (`__all__` declarations) make codebases navigable. For evaluation frameworks:

```
evaluation_framework/
├── evaluators/           # Core evaluation logic
│   ├── __init__.py      # Public API (__all__ declaration)
│   ├── base.py          # Base classes/protocols
│   ├── semantic.py      # Specific evaluators
│   └── _internal.py     # Private implementation details
├── aggregators/          # Multi-level aggregation
│   ├── strategies.py    # Aggregation algorithms
│   └── hierarchical.py  # Dataset/experiment-level
├── models/               # Data structures (Pydantic models)
│   ├── case.py
│   ├── result.py
│   └── config.py
├── registry.py           # Plugin registration
├── serialization/        # Persistence layer
└── renderers/            # Output formatting
```

The separation principle: **data models inherit from serialization bases** (like `SerializableDictDot` in Great Expectations or Pydantic's `BaseModel`), **business logic operates on these models**, and **presentation layers transform results** without modifying core logic. This prevents the anti-pattern of mixing JSON serialization concerns with evaluation algorithms.

### Class hierarchies for extensible plugin systems

Modern Python frameworks increasingly favor **composition over inheritance**, but strategic inheritance patterns still provide value. The key insight: use **shallow, focused hierarchies** rather than deep inheritance trees.

**Great Expectations' expectation hierarchy** shows the right approach—a base `Expectation` class with specialized children for common patterns (`ColumnMapExpectation` for row-wise checks, `ColumnAggregateExpectation` for statistics, `BatchExpectation` for table-level). This provides **reusable scaffolding** while keeping hierarchies shallow (2-3 levels maximum).

```python
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

T_co = TypeVar('T_co', covariant=True)

# Base protocol - structural typing
class Evaluator(Protocol):
    def evaluate(self, case: EvalCase) -> EvalResult: ...

# Base class for common patterns
class PerCaseEvaluator(ABC):
    """Evaluates individual cases - reusable template"""
    
    @abstractmethod
    def compute_score(self, case: EvalCase) -> float:
        """Subclasses implement scoring logic"""
        pass
    
    def evaluate(self, case: EvalCase) -> EvalResult:
        """Template method - reusable workflow"""
        score = self.compute_score(case)
        passed = score >= self.threshold
        return EvalResult(
            case_id=case.id,
            score=score,
            passed=passed,
            metadata=self._gather_metadata(case)
        )

# Concrete implementations - shallow hierarchy
class SemanticSimilarityEvaluator(PerCaseEvaluator):
    def compute_score(self, case: EvalCase) -> float:
        return cosine_similarity(
            embed(case.output),
            embed(case.expected)
        )
```

**Protocols over abstract base classes** emerged as a consistent recommendation. PEP 544's Protocol enables structural subtyping—classes match interfaces based on method signatures rather than explicit inheritance. This is transformative for evaluation frameworks where users want to add custom evaluators without importing your base classes.

```python
from typing import Protocol, runtime_checkable

@runtime_checkable
class DatasetEvaluator(Protocol):
    """Users implement this without inheritance"""
    def evaluate_dataset(
        self, 
        cases: list[EvalCase]
    ) -> dict[str, float]: ...

# User code - no imports needed
class DiversityScorer:
    def evaluate_dataset(self, cases):
        outputs = [c.output for c in cases]
        return {
            'diversity': len(set(outputs)) / len(outputs),
            'avg_length': np.mean([len(o) for o in outputs])
        }

# Framework validates at runtime
def run_dataset_metrics(data, evaluator: DatasetEvaluator):
    return evaluator.evaluate_dataset(data)  # Type-safe
```

**Hypothesis demonstrates composition-first design**—strategies are composable objects, not inherited classes. This pattern applies directly to evaluation frameworks: rather than forcing users to inherit from `BaseEvaluator`, provide building blocks that compose.

```python
# Composition over inheritance
class EvaluationPipeline:
    def __init__(self):
        self.evaluators: list[Evaluator] = []
        self.aggregators: list[Aggregator] = []
    
    def add_evaluator(self, evaluator: Evaluator) -> 'EvaluationPipeline':
        self.evaluators.append(evaluator)
        return self
    
    def add_aggregator(self, aggregator: Aggregator) -> 'EvaluationPipeline':
        self.aggregators.append(aggregator)
        return self

# Usage - compose without inheritance
pipeline = (EvaluationPipeline()
    .add_evaluator(SemanticSimilarity())
    .add_evaluator(FactualCorrectness())
    .add_aggregator(RobustMeanAggregator())
)
```

### Registry patterns versus dependency injection

**Decorator-based registration** dominates Python frameworks for good reason—it's explicit, self-documenting, and Pythonic. Both pytest (via pluggy) and evaluation frameworks benefit from this pattern.

```python
# Modern registry pattern with type safety
from typing import TypeVar, Type, Callable, Protocol

T = TypeVar('T')

class EvaluatorRegistry:
    _evaluators: dict[str, Type[Evaluator]] = {}
    
    @classmethod
    def register(cls, name: str) -> Callable[[Type[T]], Type[T]]:
        """Decorator preserves class type for IDE support"""
        def decorator(evaluator_cls: Type[T]) -> Type[T]:
            cls._evaluators[name] = evaluator_cls
            return evaluator_cls  # Return unchanged for composition
        return decorator
    
    @classmethod
    def get(cls, name: str) -> Type[Evaluator]:
        if name not in cls._evaluators:
            raise ValueError(f"Unknown evaluator: {name}")
        return cls._evaluators[name]

@EvaluatorRegistry.register('semantic_similarity')
class SemanticSimilarity:
    """Automatically registered on import"""
    pass

# Alternative: Auto-registration via __init_subclass__ (PEP 487)
class AutoRegisterEvaluator:
    _registry: dict[str, Type['AutoRegisterEvaluator']] = {}
    
    def __init_subclass__(cls, *, register_as: str = None, **kwargs):
        super().__init_subclass__(**kwargs)
        name = register_as or cls.__name__
        cls._registry[name] = cls

class ExactMatch(AutoRegisterEvaluator, register_as='exact_match'):
    pass  # Automatically registered
```

The **pluggy approach** from pytest provides sophisticated hook-based registration for complex plugin systems. This matters when you need **1:N relationships**—one hook specification with multiple implementations that all execute.

```python
import pluggy

hookspec = pluggy.HookspecMarker("evalframework")
hookimpl = pluggy.HookimplMarker("evalframework")

class EvalHooks:
    """Hook specifications - the contract"""
    
    @hookspec
    def eval_configure(self, config: Config):
        """Called during framework initialization"""
        pass
    
    @hookspec(firstresult=True)
    def eval_preprocess_case(self, case: EvalCase) -> EvalCase:
        """First non-None result is used"""
        pass

# Plugin implementation
class CustomPlugin:
    @hookimpl
    def eval_configure(self, config):
        config.add_custom_metric('my_metric')
    
    @hookimpl(tryfirst=True)  # Execute before other plugins
    def eval_preprocess_case(self, case):
        # Modify case before evaluation
        return case.with_normalized_text()

# Registration
pm = pluggy.PluginManager("evalframework")
pm.add_hookspecs(EvalHooks)
pm.register(CustomPlugin())

# Execution - calls all registered implementations
pm.hook.eval_configure(config=my_config)
```

**Dependency injection patterns** shine when managing **complex lifecycles and configurations**. The `dependency-injector` library pattern works well for evaluation frameworks that need database connections, API clients, or expensive model loading.

```python
from dependency_injector import containers, providers
from dependency_injector.wiring import Provide, inject

class EvaluationContainer(containers.DeclarativeContainer):
    config = providers.Configuration()
    
    # Singleton for expensive resources
    embedding_model = providers.Singleton(
        EmbeddingModel,
        model_name=config.model.name,
        device=config.model.device
    )
    
    # Factory for per-evaluation instances
    semantic_evaluator = providers.Factory(
        SemanticSimilarity,
        model=embedding_model,
        threshold=config.thresholds.semantic
    )

@inject
def run_evaluation(
    cases: list[EvalCase],
    evaluator: SemanticSimilarity = Provide[EvaluationContainer.semantic_evaluator]
) -> list[EvalResult]:
    return [evaluator.evaluate(case) for case in cases]
```

**FastAPI's built-in DI** demonstrates elegant dependency injection for web contexts, applicable when building evaluation APIs. The pattern of **generator-based dependencies** handles setup/teardown cleanly.

```python
from fastapi import Depends

async def get_evaluator_session():
    """Manages evaluator lifecycle"""
    session = EvaluatorSession()
    await session.initialize()
    try:
        yield session
    finally:
        await session.cleanup()

@app.post("/evaluate")
async def evaluate(
    request: EvalRequest,
    session = Depends(get_evaluator_session)
):
    return await session.run_evaluation(request.cases)
```

**Trade-off analysis:** Registry patterns work best for **plugin discovery** (finding all evaluators), while DI excels at **dependency management** (providing configured instances). Combine both—use registries to discover evaluators, DI containers to instantiate them with dependencies.

### Serialization and deserialization of extensible types

**Pydantic v2's approach** to custom serialization provides the gold standard for evaluation frameworks. The `__get_pydantic_core_schema__` method enables full control over validation and serialization while maintaining type safety.

```python
from pydantic import BaseModel, GetCoreSchemaHandler
from pydantic_core import core_schema
from typing import Any

class EvaluatorReference:
    """Custom type that serializes to name, deserializes to instance"""
    def __init__(self, evaluator: Evaluator):
        self.evaluator = evaluator
    
    @classmethod
    def __get_pydantic_core_schema__(
        cls,
        source_type: Any,
        handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        return core_schema.json_or_python_schema(
            # JSON: serialize to evaluator name
            json_schema=core_schema.str_schema(),
            # Python: accept Evaluator instances
            python_schema=core_schema.is_instance_schema(Evaluator),
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda v: v.evaluator.__class__.__name__
            )
        )

class EvaluationConfig(BaseModel):
    evaluators: list[EvaluatorReference]
    dataset: str

# Usage
config = EvaluationConfig(
    evaluators=[
        EvaluatorReference(SemanticSimilarity()),
        EvaluatorReference(ExactMatch())
    ],
    dataset="test_data.json"
)

# Serializes to clean JSON
print(config.model_dump())
# {'evaluators': ['SemanticSimilarity', 'ExactMatch'], 'dataset': 'test_data.json'}
```

**Field-level serializers** handle common cases elegantly, especially for **context-aware serialization** where output varies based on usage.

```python
from pydantic import BaseModel, field_serializer, FieldSerializationInfo

class EvaluationResult(BaseModel):
    case_id: str
    score: float
    details: dict[str, Any]
    
    @field_serializer('details', mode='plain')
    @classmethod
    def serialize_details(cls, v: dict, info: FieldSerializationInfo) -> dict:
        """Conditionally include details based on context"""
        if isinstance(info.context, dict):
            include_full = info.context.get('include_details', False)
            if not include_full:
                return {}  # Omit for summaries
        return v

# Use with context
result.model_dump(context={'include_details': False})  # Minimal output
result.model_dump(context={'include_details': True})   # Full details
```

**Polymorphic serialization** poses challenges when evaluator results vary by type. The `SerializeAsAny` pattern and discriminated unions solve this.

```python
from pydantic import BaseModel, SerializeAsAny, Field
from typing import Literal

# Base result
class EvalResult(BaseModel):
    evaluator_type: str
    score: float

# Specialized results with extra fields
class SemanticResult(EvalResult):
    evaluator_type: Literal['semantic'] = 'semantic'
    embedding_distance: float
    similarity_breakdown: dict[str, float]

class FactCheckResult(EvalResult):
    evaluator_type: Literal['fact_check'] = 'fact_check'
    verified_claims: list[str]
    contradictions: list[str]

# Container that preserves subclass fields
class EvaluationReport(BaseModel):
    results: list[SerializeAsAny[EvalResult]]  # Includes subclass fields
    
    # Alternative: Discriminated union for type safety
    results_typed: list[SemanticResult | FactCheckResult] = Field(
        discriminator='evaluator_type'
    )
```

**Great Expectations' SerializableDictDot pattern** provides an alternative for frameworks preferring explicit control. This approach separates serialization logic from business logic more cleanly than mixing concerns in model definitions.

```python
class SerializableBase:
    """Base for serializable evaluation components"""
    
    def to_json_dict(self) -> dict:
        """Override for custom serialization"""
        return self._convert_to_serializable(self.__dict__)
    
    @classmethod
    def from_json_dict(cls, data: dict):
        """Override for custom deserialization"""
        return cls(**data)
    
    def _convert_to_serializable(self, obj):
        """Recursively handle special types"""
        if isinstance(obj, dict):
            return {k: self._convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._convert_to_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        return obj
```

**Storage backend abstraction** from Great Expectations enables pluggable persistence—filesystem, S3, databases—without changing serialization logic.

```python
from abc import ABC, abstractmethod

class StoreBackend(ABC):
    @abstractmethod
    def save(self, key: str, data: dict) -> None: ...
    
    @abstractmethod
    def load(self, key: str) -> dict: ...

class FilesystemStore(StoreBackend):
    def save(self, key: str, data: dict):
        path = self.base_path / f"{key}.json"
        path.write_text(json.dumps(data))
    
    def load(self, key: str) -> dict:
        path = self.base_path / f"{key}.json"
        return json.loads(path.read_text())

class S3Store(StoreBackend):
    def save(self, key: str, data: dict):
        self.s3_client.put_object(
            Bucket=self.bucket,
            Key=f"{self.prefix}/{key}.json",
            Body=json.dumps(data)
        )
```

## Extensibility patterns for evaluation frameworks

### Multi-phase evaluation architecture

**The MapReduce pattern** for evaluation pipelines emerged as the dominant approach across MLflow, Evidently, and research literature. The phases: **Map** (per-case evaluation), **Partition** (group related cases), **Reduce** (aggregate within groups), **Final Reduce** (experiment-level metrics).

```python
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from typing import Callable, TypeVar

T = TypeVar('T')
K = TypeVar('K')
V = TypeVar('V')

class EvaluationPipeline:
    """Three-phase evaluation: per-case → group → experiment"""
    
    def __init__(self, n_workers: int = 4):
        self.n_workers = n_workers
        self.evaluators: list[Evaluator] = []
        self.group_by: Callable[[EvalCase], str] = lambda c: 'default'
        self.aggregation_strategy = RobustAggregation()
    
    def add_evaluator(self, evaluator: Evaluator):
        self.evaluators.append(evaluator)
        return self
    
    def set_grouping(self, key_fn: Callable[[EvalCase], str]):
        """Define how to partition cases"""
        self.group_by = key_fn
        return self
    
    def _evaluate_case(self, case: EvalCase) -> dict[str, float]:
        """Phase 1: Per-case evaluation (parallelizable)"""
        scores = {}
        for evaluator in self.evaluators:
            name = evaluator.__class__.__name__
            scores[name] = evaluator.evaluate(case).score
        return {'case_id': case.id, 'group': self.group_by(case), **scores}
    
    def evaluate(self, cases: list[EvalCase]) -> EvaluationReport:
        # Phase 1: MAP - parallel per-case evaluation
        with ProcessPoolExecutor(max_workers=self.n_workers) as executor:
            case_results = list(executor.map(self._evaluate_case, cases))
        
        # Phase 2: PARTITION - group by key
        groups = defaultdict(list)
        for result in case_results:
            group_key = result.pop('group')
            groups[group_key].append(result)
        
        # Phase 3: REDUCE - aggregate per group
        group_aggregates = {}
        for group_key, group_results in groups.items():
            group_aggregates[group_key] = self._aggregate_group(group_results)
        
        # Phase 4: FINAL REDUCE - experiment-level metrics
        experiment_metrics = self._aggregate_experiment(group_aggregates)
        
        return EvaluationReport(
            per_case=case_results,
            per_group=group_aggregates,
            experiment=experiment_metrics
        )
    
    def _aggregate_group(self, results: list[dict]) -> dict[str, Any]:
        """Aggregate within a group"""
        aggregated = {}
        for metric_name in self.evaluators:
            name = metric_name.__class__.__name__
            scores = [r[name] for r in results]
            aggregated[name] = self.aggregation_strategy.aggregate(scores)
        return aggregated
    
    def _aggregate_experiment(self, groups: dict) -> dict[str, Any]:
        """Experiment-level: cross-group statistics"""
        metrics = {}
        
        # Example: variance across groups
        for evaluator in self.evaluators:
            name = evaluator.__class__.__name__
            group_means = [
                g[name]['mean'] 
                for g in groups.values()
            ]
            metrics[f'{name}_cross_group_variance'] = np.var(group_means)
            metrics[f'{name}_worst_group'] = min(group_means)
            metrics[f'{name}_best_group'] = max(group_means)
        
        return metrics
```

**MLflow's EvaluatorBundle** pattern elegantly handles multiple evaluators with different configurations, then merges results.

```python
from dataclasses import dataclass
from typing import Any

@dataclass
class EvaluatorBundle:
    name: str
    evaluator: Evaluator
    config: dict[str, Any]

class MultiEvaluatorRunner:
    """Run multiple evaluators and merge results"""
    
    def __init__(self, evaluators: list[tuple[str, Evaluator, dict]]):
        self.bundles = [
            EvaluatorBundle(name, evaluator, config)
            for name, evaluator, config in evaluators
        ]
    
    def evaluate(self, data: list[EvalCase]) -> dict[str, Any]:
        all_metrics = {}
        all_artifacts = {}
        
        for bundle in self.bundles:
            result = bundle.evaluator.evaluate(data, **bundle.config)
            
            # Namespace metrics by evaluator name
            all_metrics[bundle.name] = result.metrics
            all_artifacts[bundle.name] = result.artifacts
        
        return {
            'metrics': self._flatten_metrics(all_metrics),
            'artifacts': all_artifacts
        }
    
    def _flatten_metrics(self, nested: dict) -> dict:
        """Flatten namespaced metrics: semantic.score → semantic_score"""
        flat = {}
        for evaluator_name, metrics in nested.items():
            for metric_name, value in metrics.items():
                flat[f'{evaluator_name}_{metric_name}'] = value
        return flat
```

### Dataset-level versus case-level evaluations

**The Descriptor pattern** from Evidently elegantly separates row-level (per-case) from dataset-level (dataset) evaluation. This architectural choice prevents forcing dataset metrics through per-case interfaces.

```python
from typing import Protocol

class PerCaseEvaluator(Protocol):
    """Operates on individual cases"""
    def evaluate(self, case: EvalCase) -> float: ...

class DatasetEvaluator(Protocol):
    """Operates on entire dataset"""
    def evaluate_dataset(self, cases: list[EvalCase]) -> dict[str, float]: ...

# Dataset-only metrics that don't make sense per-case
class DiversityMetric:
    """Measures output diversity - dataset-level only"""
    def evaluate_dataset(self, cases: list[EvalCase]) -> dict[str, float]:
        outputs = [c.output for c in cases]
        unique_outputs = set(outputs)
        return {
            'diversity_ratio': len(unique_outputs) / len(outputs),
            'unique_count': len(unique_outputs),
            'total_count': len(outputs)
        }

class ConsistencyMetric:
    """Measures consistency for similar inputs - dataset-level"""
    def evaluate_dataset(self, cases: list[EvalCase]) -> dict[str, float]:
        # Group similar inputs
        groups = self._cluster_similar_inputs(cases)
        
        # Measure output variance within groups
        variances = []
        for group in groups:
            outputs = [cases[i].output for i in group]
            variance = self._output_similarity_variance(outputs)
            variances.append(variance)
        
        return {
            'consistency_score': 1.0 - np.mean(variances),
            'num_clusters': len(groups)
        }
```

**The MetricValue bundle** from MLflow combines per-case and aggregate results in a single return object—practical for metrics that compute both simultaneously.

```python
from dataclasses import dataclass
from typing import Optional

@dataclass
class MetricValue:
    """Bundles per-case scores with aggregate statistics"""
    scores: list[float]  # Per-case
    justifications: list[str]  # Per-case explanations
    aggregate_results: dict[str, float]  # Dataset-level

class ScoredEvaluator:
    """Evaluator that returns both per-case and aggregate"""
    
    def evaluate(self, cases: list[EvalCase]) -> MetricValue:
        scores = []
        justifications = []
        
        # Per-case evaluation
        for case in cases:
            score = self._score_case(case)
            justification = self._justify_score(case, score)
            scores.append(score)
            justifications.append(justification)
        
        # Aggregate computation
        aggregate = {
            'mean': np.mean(scores),
            'std': np.std(scores),
            'pass_rate': sum(s >= 0.7 for s in scores) / len(scores),
            'p50': np.percentile(scores, 50),
            'p90': np.percentile(scores, 90)
        }
        
        return MetricValue(
            scores=scores,
            justifications=justifications,
            aggregate_results=aggregate
        )
```

### Visitor pattern for flexible evaluation

The **Visitor pattern** enables adding new evaluation operations without modifying case structures—critical when users want custom evaluators on your data structures.

```python
from abc import ABC, abstractmethod

# Element interface
class EvalCase(ABC):
    @abstractmethod
    def accept(self, visitor: 'CaseVisitor') -> Any:
        pass

class TextCase(EvalCase):
    def __init__(self, input: str, output: str, expected: str):
        self.input = input
        self.output = output
        self.expected = expected
    
    def accept(self, visitor: 'CaseVisitor') -> Any:
        return visitor.visit_text_case(self)

class CodeCase(EvalCase):
    def __init__(self, prompt: str, code: str, test_results: dict):
        self.prompt = prompt
        self.code = code
        self.test_results = test_results
    
    def accept(self, visitor: 'CaseVisitor') -> Any:
        return visitor.visit_code_case(self)

# Visitor interface
class CaseVisitor(ABC):
    @abstractmethod
    def visit_text_case(self, case: TextCase) -> Any:
        pass
    
    @abstractmethod
    def visit_code_case(self, case: CodeCase) -> Any:
        pass

# Concrete visitors = different evaluation strategies
class BLEUEvaluator(CaseVisitor):
    """Computes BLEU scores for text cases"""
    def visit_text_case(self, case: TextCase) -> float:
        return calculate_bleu(case.output, case.expected)
    
    def visit_code_case(self, case: CodeCase) -> float:
        # BLEU not applicable to code
        return 0.0

class ExecutionEvaluator(CaseVisitor):
    """Evaluates code execution results"""
    def visit_text_case(self, case: TextCase) -> float:
        return 0.0  # Not applicable
    
    def visit_code_case(self, case: CodeCase) -> float:
        return case.test_results.get('pass_rate', 0.0)

# Usage: swap evaluators without changing case classes
cases = [
    TextCase("Translate", "Hello world", "Hola mundo"),
    CodeCase("Sort array", "def sort(arr): ...", {"pass_rate": 0.9})
]

bleu_eval = BLEUEvaluator()
exec_eval = ExecutionEvaluator()

for case in cases:
    bleu_score = case.accept(bleu_eval)
    exec_score = case.accept(exec_eval)
    print(f"BLEU: {bleu_score}, Execution: {exec_score}")
```

### Strategy pattern for custom aggregation

**Swappable aggregation strategies** enable users to choose statistical methods without rewriting evaluation pipelines. This pattern appears consistently across ML frameworks.

```python
from abc import ABC, abstractmethod
from typing import Protocol

class AggregationStrategy(Protocol):
    """Protocol for aggregation strategies"""
    def aggregate(self, values: list[float]) -> dict[str, float]: ...

class MeanAggregation:
    """Standard mean/std aggregation"""
    def aggregate(self, values: list[float]) -> dict[str, float]:
        return {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values)
        }

class RobustAggregation:
    """Outlier-resistant aggregation"""
    def aggregate(self, values: list[float]) -> dict[str, float]:
        arr = np.array(values)
        # Remove outliers (5th-95th percentile)
        filtered = arr[
            (arr >= np.percentile(arr, 5)) & 
            (arr <= np.percentile(arr, 95))
        ]
        return {
            'robust_mean': np.mean(filtered),
            'median': np.median(values),
            'iqr': np.percentile(values, 75) - np.percentile(values, 25),
            'outlier_count': len(values) - len(filtered)
        }

class BootstrapAggregation:
    """Confidence intervals via bootstrapping"""
    def __init__(self, n_bootstrap: int = 1000, confidence: float = 0.95):
        self.n_bootstrap = n_bootstrap
        self.confidence = confidence
    
    def aggregate(self, values: list[float]) -> dict[str, float]:
        means = []
        for _ in range(self.n_bootstrap):
            sample = np.random.choice(values, size=len(values), replace=True)
            means.append(np.mean(sample))
        
        lower_p = (1 - self.confidence) / 2
        upper_p = 1 - lower_p
        
        return {
            'mean': np.mean(values),
            'ci_lower': np.percentile(means, lower_p * 100),
            'ci_upper': np.percentile(means, upper_p * 100),
            'bootstrap_std': np.std(means)
        }

# Composable aggregator that uses strategy
class MetricAggregator:
    def __init__(self, strategy: AggregationStrategy = None):
        self.strategy = strategy or MeanAggregation()
    
    def set_strategy(self, strategy: AggregationStrategy):
        """Runtime strategy swapping"""
        self.strategy = strategy
    
    def aggregate_results(
        self,
        results: list[EvalResult]
    ) -> dict[str, dict[str, float]]:
        # Group by metric
        by_metric = defaultdict(list)
        for result in results:
            for metric_name, score in result.scores.items():
                by_metric[metric_name].append(score)
        
        # Apply strategy to each metric
        aggregated = {}
        for metric_name, scores in by_metric.items():
            aggregated[metric_name] = self.strategy.aggregate(scores)
        
        return aggregated

# Usage
aggregator = MetricAggregator(MeanAggregation())
results1 = aggregator.aggregate_results(eval_results)

# Switch to robust aggregation for noisy data
aggregator.set_strategy(RobustAggregation())
results2 = aggregator.aggregate_results(eval_results)
```

### Hierarchical aggregation for experiment-wide metrics

**Three-level aggregation** (case → group → experiment) enables sophisticated analysis. This pattern from MLflow and academic literature on evaluation systems provides the structure for understanding performance across different slices.

```python
class HierarchicalAggregator:
    """Implements three-level aggregation hierarchy"""
    
    def __init__(self, strategy: AggregationStrategy = None):
        self.strategy = strategy or MeanAggregation()
    
    def aggregate_hierarchical(
        self,
        cases: list[EvalCase],
        results: list[EvalResult],
        metadata: list[dict]
    ) -> HierarchicalReport:
        # Level 1: Per-case (already computed)
        per_case = results
        
        # Level 2: Per-group aggregation
        groups = self._partition_by_metadata(results, metadata)
        per_group = {
            group_key: self._aggregate_group(group_results)
            for group_key, group_results in groups.items()
        }
        
        # Level 3: Experiment-wide
        experiment = self._aggregate_experiment(per_group)
        
        return HierarchicalReport(
            per_case=per_case,
            per_group=per_group,
            experiment=experiment
        )
    
    def _partition_by_metadata(
        self,
        results: list[EvalResult],
        metadata: list[dict]
    ) -> dict[str, list[EvalResult]]:
        """Group results by metadata attributes"""
        groups = defaultdict(list)
        for result, meta in zip(results, metadata):
            # Support multiple grouping dimensions
            category = meta.get('category', 'default')
            difficulty = meta.get('difficulty', 'unknown')
            group_key = f"{category}:{difficulty}"
            groups[group_key].append(result)
        return groups
    
    def _aggregate_group(self, results: list[EvalResult]) -> dict[str, Any]:
        """Aggregate within a single group"""
        by_metric = defaultdict(list)
        for result in results:
            for metric_name, score in result.scores.items():
                by_metric[metric_name].append(score)
        
        group_stats = {
            'count': len(results),
            'metrics': {}
        }
        for metric_name, scores in by_metric.items():
            group_stats['metrics'][metric_name] = \
                self.strategy.aggregate(scores)
        
        return group_stats
    
    def _aggregate_experiment(self, groups: dict) -> dict[str, Any]:
        """Cross-group analysis for experiment-level insights"""
        experiment = {
            'total_cases': sum(g['count'] for g in groups.values()),
            'num_groups': len(groups),
            'metrics': {}
        }
        
        # Collect all metrics
        all_metrics = set()
        for group in groups.values():
            all_metrics.update(group['metrics'].keys())
        
        # Cross-group statistics per metric
        for metric_name in all_metrics:
            group_means = []
            group_counts = []
            
            for group in groups.values():
                if metric_name in group['metrics']:
                    group_means.append(group['metrics'][metric_name]['mean'])
                    group_counts.append(group['count'])
            
            # Weighted average across groups
            weighted_mean = np.average(group_means, weights=group_counts)
            
            experiment['metrics'][metric_name] = {
                'overall_mean': weighted_mean,
                'across_group_variance': np.var(group_means),
                'worst_group_mean': min(group_means),
                'best_group_mean': max(group_means),
                'group_count': len(group_means)
            }
        
        return experiment
```

## Technical debt prevention

### API stability with semantic versioning

**Strict semantic versioning** combined with **explicit public API declarations** prevents accidental breakage. The pattern from Django and Flask: use `__all__` to declare stability boundaries.

```python
# myframework/__init__.py
__version__ = "2.1.0"

# Explicit public API - only these are stable
__all__ = [
    'Evaluator',
    'EvalCase',
    'EvalResult',
    'EvaluationPipeline',
    'register_evaluator',
]

# Public classes
from .evaluators import Evaluator
from .models import EvalCase, EvalResult
from .pipeline import EvaluationPipeline
from .registry import register_evaluator

# Private modules (not in __all__)
from ._internal import SomeInternalHelper  # Can change anytime
```

**Python 3.13's `@deprecated` decorator** integrates deprecation with the type system—type checkers warn about deprecated usage before runtime.

```python
from warnings import deprecated

@deprecated("Use new_evaluator() instead. Will be removed in v3.0")
def old_evaluator(data: list) -> float:
    """Deprecated evaluator"""
    return new_evaluator(data)

@deprecated("The 'legacy' parameter is deprecated")
def process(
    data: list,
    legacy: bool = False  # Type checkers will warn
) -> Result:
    if legacy:
        return legacy_process(data)
    return modern_process(data)
```

**Multi-phase deprecation** gives users time to migrate. Django's pattern: announce in version N, remove in N+2.

```python
import warnings

class Framework:
    def old_method(self, param: str) -> str:
        warnings.warn(
            "old_method() is deprecated since v2.0 and will be removed in v3.0. "
            "Use new_method() instead.",
            DeprecationWarning,
            stacklevel=2  # Show caller location
        )
        return self.new_method(param)
    
    def new_method(self, param: str) -> str:
        """Replacement method"""
        return param.upper()
```

### Type system best practices for maintainability

**PEP 695's modern generic syntax** (Python 3.12+) dramatically improves readability and enables better type inference.

```python
# Old style (avoid)
from typing import Generic, TypeVar

T = TypeVar('T')
ResultT = TypeVar('ResultT', bound='EvalResult')

class Evaluator(Generic[ResultT]):
    def evaluate(self, case: EvalCase) -> ResultT:
        pass

# New style (Python 3.12+) - cleaner, better inference
class Evaluator[T: EvalResult]:
    def evaluate(self, case: EvalCase) -> T:
        pass

# Generic type aliases
type EvaluatorFactory[T] = Callable[[Config], Evaluator[T]]

# Generic functions
def run_evaluators[T: EvalResult](
    evaluators: list[Evaluator[T]],
    cases: list[EvalCase]
) -> list[T]:
    return [e.evaluate(c) for e in evaluators for c in cases]
```

**PEP 612's ParamSpec** preserves function signatures through decorators—essential for evaluation frameworks that wrap user functions.

```python
from typing import Callable, ParamSpec, TypeVar

P = ParamSpec('P')
R = TypeVar('R')

def retry_on_error(f: Callable[P, R]) -> Callable[P, R]:
    """Decorator that preserves exact signature"""
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        for attempt in range(3):
            try:
                return f(*args, **kwargs)
            except Exception as e:
                if attempt == 2:
                    raise
                continue
        raise RuntimeError("Unreachable")
    return wrapper

@retry_on_error
def evaluate_with_llm(
    prompt: str,
    model: str,
    temperature: float = 0.7
) -> float:
    """Type checker knows exact signature after decoration"""
    pass

# Type-safe call
score = evaluate_with_llm("test", "gpt-4", temperature=0.5)  # ✓ Type checks
```

**Protocols over inheritance** for maximum flexibility. Users implement interfaces without importing your base classes.

```python
from typing import Protocol, runtime_checkable

@runtime_checkable
class Evaluator(Protocol):
    """Structural type - no inheritance required"""
    def evaluate(self, case: EvalCase) -> EvalResult: ...

@runtime_checkable
class Aggregator(Protocol):
    def aggregate(self, results: list[EvalResult]) -> dict[str, float]: ...

# Users' code - no framework imports
class MyCustomEvaluator:
    def evaluate(self, case):
        return EvalResult(score=0.9)

# Framework validates structure
def run_pipeline(evaluator: Evaluator, cases: list[EvalCase]):
    return [evaluator.evaluate(c) for c in cases]

# Works! Type checker validates MyCustomEvaluator matches Evaluator protocol
run_pipeline(MyCustomEvaluator(), cases)
```

**TypedDict for configuration structures** provides typed dictionaries without runtime overhead.

```python
from typing import TypedDict, NotRequired

class EvaluatorConfig(TypedDict):
    """Type-safe configuration"""
    name: str
    threshold: float
    timeout: NotRequired[int]  # Optional field (Python 3.11+)
    retries: NotRequired[int]

def create_evaluator(config: EvaluatorConfig) -> Evaluator:
    # Type checker validates config structure
    return Evaluator(
        name=config['name'],
        threshold=config['threshold'],
        timeout=config.get('timeout', 30)
    )

# Usage
config: EvaluatorConfig = {
    'name': 'semantic',
    'threshold': 0.8
    # timeout omitted - OK due to NotRequired
}
```

### Minimizing breaking changes through design

**Builder pattern** for complex objects allows adding parameters without breaking existing code.

```python
class EvaluationPipeline:
    """Fluent interface prevents breaking changes"""
    
    def __init__(self):
        self._evaluators = []
        self._aggregators = []
        self._filters = []
        self._config = {}
    
    def add_evaluator(self, evaluator: Evaluator) -> 'EvaluationPipeline':
        self._evaluators.append(evaluator)
        return self
    
    def add_aggregator(self, aggregator: Aggregator) -> 'EvaluationPipeline':
        self._aggregators.append(aggregator)
        return self
    
    # New method added in v2.1 - doesn't break existing code
    def add_filter(self, filter_fn: Callable) -> 'EvaluationPipeline':
        self._filters.append(filter_fn)
        return self
    
    # New method in v2.2 - still non-breaking
    def configure(self, **kwargs) -> 'EvaluationPipeline':
        self._config.update(kwargs)
        return self
    
    def build(self) -> Pipeline:
        return Pipeline(
            self._evaluators,
            self._aggregators,
            self._filters,
            self._config
        )

# v1.0 code still works
pipeline = EvaluationPipeline().add_evaluator(e1).build()

# v2.2 code uses new features
pipeline = (EvaluationPipeline()
    .add_evaluator(e1)
    .add_filter(lambda c: len(c.output) > 10)
    .configure(parallel=True)
    .build()
)
```

**Keyword-only arguments** prevent breaking changes when adding parameters.

```python
# Version 1.0
def evaluate(
    cases: list[EvalCase],
    evaluator: Evaluator
) -> list[EvalResult]:
    pass

# Version 1.1 - Add optional parameter (backward compatible)
def evaluate(
    cases: list[EvalCase],
    evaluator: Evaluator,
    *,  # Force keyword-only for new params
    parallel: bool = False,  # New parameter - non-breaking
    timeout: int = 30  # Another new parameter
) -> list[EvalResult]:
    pass

# Old code still works
evaluate(cases, evaluator)

# New code uses new features
evaluate(cases, evaluator, parallel=True, timeout=60)
```

**Feature flags** for gradual rollout and A/B testing of new behaviors.

```python
class Framework:
    def __init__(
        self,
        *,
        use_new_aggregation: bool = False,  # Feature flag
        use_parallel_evaluation: bool = False
    ):
        self.new_aggregation = use_new_aggregation
        self.parallel = use_parallel_evaluation
    
    def evaluate(self, cases: list[EvalCase]) -> Results:
        if self.parallel:
            return self._parallel_evaluate(cases)
        return self._sequential_evaluate(cases)
    
    def aggregate(self, results: list[EvalResult]) -> dict:
        if self.new_aggregation:
            return self._new_aggregation(results)
        return self._legacy_aggregation(results)
```

### Testing strategies for framework code

**Property-based testing with Hypothesis** catches edge cases you didn't think of—essential for frameworks that must handle arbitrary user inputs.

```python
from hypothesis import given, strategies as st, settings
from hypothesis.stateful import RuleBasedStateMachine, rule, invariant

# Property tests for core functionality
@given(st.lists(st.floats(min_value=0.0, max_value=1.0)))
def test_aggregation_bounds(scores):
    """Aggregated score should be within input bounds"""
    if not scores:
        return
    result = aggregate(scores)
    assert min(scores) <= result['mean'] <= max(scores)

@given(st.lists(st.text(min_size=1), min_size=1))
def test_evaluator_never_crashes(texts):
    """Evaluator should handle any text input"""
    evaluator = TextEvaluator()
    for text in texts:
        case = EvalCase(input=text, output=text, expected=text)
        result = evaluator.evaluate(case)  # Should not raise
        assert 0.0 <= result.score <= 1.0

# Stateful testing for complex interactions
class EvaluationPipelineStateMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.pipeline = EvaluationPipeline()
        self.evaluator_count = 0
    
    @rule(evaluator=st.sampled_from(['semantic', 'exact', 'fuzzy']))
    def add_evaluator(self, evaluator):
        self.pipeline.add_evaluator(create_evaluator(evaluator))
        self.evaluator_count += 1
    
    @rule()
    def run_pipeline(self):
        if self.evaluator_count > 0:
            cases = [EvalCase("test", "output", "expected")]
            results = self.pipeline.evaluate(cases)
            assert len(results) == 1
    
    @invariant()
    def evaluator_count_consistent(self):
        assert len(self.pipeline.evaluators) == self.evaluator_count

# Run stateful tests
TestPipeline = EvaluationPipelineStateMachine.TestCase
```

**Contract testing** ensures API compatibility across versions—critical for frameworks with many users.

```python
import pytest
from typing import get_type_hints

def test_public_api_signatures_unchanged():
    """Regression test: public API signatures must not change"""
    from myframework import Evaluator, EvalCase, EvalResult
    
    # Test Evaluator protocol
    hints = get_type_hints(Evaluator.evaluate)
    assert 'case' in hints
    assert hints['case'] == EvalCase
    assert hints['return'] == EvalResult
    
    # Test EvalResult structure
    result = EvalResult(case_id='test', score=0.9, passed=True)
    assert hasattr(result, 'case_id')
    assert hasattr(result, 'score')
    assert hasattr(result, 'passed')

def test_backward_compatibility_old_evaluator_works():
    """Old-style evaluator from v1.0 should still work in v2.0"""
    from myframework import run_evaluation
    
    # Simulate old-style evaluator from v1.0
    class LegacyEvaluator:
        def evaluate(self, case):
            return type('Result', (), {'score': 0.8, 'passed': True})()
    
    # Should still work
    results = run_evaluation([case], LegacyEvaluator())
    assert results is not None

@pytest.mark.parametrize('version', ['v1', 'v2'])
def test_serialization_format_stable(version):
    """Ensure serialization format doesn't break"""
    result = EvalResult(case_id='test', score=0.9, passed=True)
    
    if version == 'v1':
        # v1 format
        serialized = result.to_dict()
        assert 'case_id' in serialized
        assert 'score' in serialized
    else:
        # v2 format (must be superset of v1)
        serialized = result.model_dump()
        assert 'case_id' in serialized
        assert 'score' in serialized
        # v2 can add fields, but must keep v1 fields
```

## Concrete recommendations for evaluation frameworks

### Core architecture decisions

**1. Adopt the three-tier separation pattern**—data models (Pydantic), business logic (evaluators/aggregators), presentation (renderers). This prevents technical debt accumulation.

**2. Use Protocol-based interfaces over inheritance**—enables users to implement custom evaluators without importing base classes, reducing coupling.

**3. Implement decorator-based registration with `__init_subclass__`** for automatic discovery:

```python
class Evaluator:
    _registry: dict[str, Type['Evaluator']] = {}
    
    def __init_subclass__(cls, *, register_as: str = None, **kwargs):
        super().__init_subclass__(**kwargs)
        if register_as:
            cls._registry[register_as] = cls

@dataclass
class SemanticSimilarity(Evaluator, register_as='semantic'):
    threshold: float = 0.8
    
    def evaluate(self, case: EvalCase) -> EvalResult:
        pass
```

**4. Support multi-phase evaluation** with MapReduce-style architecture for scalability:
- Map: Per-case evaluation (parallelizable)
- Partition: Group by metadata
- Reduce: Per-group aggregation
- Final: Experiment-level metrics

**5. Separate per-case and dataset-level evaluators** using distinct Protocols—some metrics genuinely only make sense at dataset level (diversity, consistency, coverage).

### Type system recommendations

**1. Use Python 3.12+ generic syntax** for cleaner, more maintainable code:

```python
class Evaluator[T: EvalResult]:
    def evaluate(self, case: EvalCase) -> T: ...

type EvaluatorRegistry[T] = dict[str, Type[Evaluator[T]]]
```

**2. Leverage ParamSpec for signature-preserving decorators**—essential if you provide decorators for evaluation functions.

**3. Define Protocols for all extension points**:

```python
@runtime_checkable
class Evaluator(Protocol):
    def evaluate(self, case: EvalCase) -> EvalResult: ...

@runtime_checkable  
class Aggregator(Protocol):
    def aggregate(self, values: list[float]) -> dict[str, float]: ...
```

### Serialization architecture

**1. Use Pydantic v2 for all data models**—superior serialization, validation, and type safety:

```python
class EvalCase(BaseModel):
    id: str
    input: str
    output: str
    expected: str
    metadata: dict[str, Any] = Field(default_factory=dict)

class EvalResult(BaseModel):
    case_id: str
    scores: dict[str, float]
    passed: bool
    details: dict[str, Any] = Field(exclude=True)  # Exclude from serialization
```

**2. Implement storage backend abstraction** for pluggable persistence—users choose filesystem, S3, database without changing code.

**3. Use discriminated unions for polymorphic results**:

```python
class BaseResult(BaseModel):
    result_type: str

class TextResult(BaseResult):
    result_type: Literal['text'] = 'text'
    bleu_score: float

class CodeResult(BaseResult):
    result_type: Literal['code'] = 'code'
    execution_success: bool

Results = Annotated[TextResult | CodeResult, Field(discriminator='result_type')]
```

### API stability practices

**1. Use `__all__` to declare stable public API**—everything else is internal and can change.

**2. Adopt semantic versioning strictly**:
- MAJOR: Breaking changes
- MINOR: New features (backward compatible)
- PATCH: Bug fixes

**3. Multi-phase deprecation**: Announce in version N, remove in N+2 minimum.

**4. Use `@deprecated` decorator (Python 3.13+)** for type-checker integration.

**5. Builder pattern for complex objects**—allows adding configuration options without breaking existing code.

**6. Keyword-only arguments for all optional parameters**:

```python
def evaluate(
    cases: list[EvalCase],
    *,  # Everything after is keyword-only
    parallel: bool = False,
    timeout: int = 30,
    aggregation: str = 'mean'
) -> Results:
    pass
```

### Testing approach

**1. Property-based tests with Hypothesis** for core algorithms—test properties that should hold for all inputs, not just examples.

**2. Contract tests for API stability**—regression tests that verify signatures and serialization formats haven't changed.

**3. Stateful testing for pipelines**—use Hypothesis's `RuleBasedStateMachine` to test complex interaction sequences.

**4. Version matrix testing**—test across Python 3.9-3.13 using tox or GitHub Actions matrix.

### Plugin extensibility

**1. Provide three extension mechanisms**:
- Decorator registration (simplest, for internal plugins)
- `__init_subclass__` (automatic discovery)
- Entry points (for third-party packages)

**2. Use Strategy pattern for aggregation**—users can plug in custom statistical methods without forking evaluation logic.

**3. Visitor pattern for evaluation operations**—enables adding new metrics without modifying case structures.

### Documentation patterns

**1. Type hints are documentation**—use them everywhere. Modern developers expect it (88% "always or often" use them according to 2024 survey).

**2. Docstrings with examples in all public functions**:

```python
def evaluate(cases: list[EvalCase], evaluator: Evaluator) -> list[EvalResult]:
    """Evaluate cases using provided evaluator.
    
    Args:
        cases: List of evaluation cases to process
        evaluator: Evaluator instance implementing evaluation logic
    
    Returns:
        List of evaluation results, one per case
    
    Example:
        >>> cases = [EvalCase(input="test", output="result", expected="result")]
        >>> evaluator = ExactMatch()
        >>> results = evaluate(cases, evaluator)
        >>> results[0].passed
        True
    """
```

**3. Architecture decision records** for major design choices—helps future maintainers understand why decisions were made.

**4. Migration guides** for each major version documenting breaking changes and upgrade paths.

This architecture, informed by the most successful Python frameworks, balances immediate usability with long-term maintainability. The patterns enable pydantic_evals and similar frameworks to start simple yet scale to sophisticated multi-level evaluation workflows without accumulating technical debt.