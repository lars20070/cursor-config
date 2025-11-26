<!-- 1cb6ec5d-607f-4739-a619-352f46b669b1 84a53c30-0be2-4a6e-9e2c-0963a8004c82 -->
# Multi-Phase Evaluation Architecture Plan

## Overview

Redesign pydantic_evals to support multi-phase evaluation with:

1. **Dataset-level evaluators** (separate from per-case)
2. **Four-phase MapReduce pipeline** (Map → Partition → Reduce → Final Reduce)
3. **Hierarchical aggregation** (case → group → experiment)
4. **Strategy pattern** for swappable aggregation methods
5. **Metadata-based grouping** for fairness analysis

## Architecture Changes

### 1. Rename and Clarify Evaluator Types

**Location**: `pydantic_evals/pydantic_evals/evaluators/evaluator.py` (refactor existing)

- Rename `Evaluator` to `PerCaseEvaluator` for clarity
- Keep all existing functionality (serialization, registry, etc.)
- Update all references throughout codebase
- This is a breaking change but improves clarity

### 2. Dataset-Level Evaluators

**Location**: `pydantic_evals/pydantic_evals/evaluators/dataset_evaluator.py` (new file)

- Create `DatasetEvaluator` base class (inheritance pattern, not Protocol) following `PerCaseEvaluator` pattern
- Must support serialization via `EvaluatorSpec` (like `PerCaseEvaluator`)
- Interface: `evaluate_dataset(cases: list[ReportCase]) -> dict[str, float]`
- Examples: Diversity, Consistency, Coverage metrics
- Register in evaluator registry alongside per-case evaluators

**Key Design Decision**: Use inheritance (not Protocol) for serialization/registry support, consistent with existing evaluator pattern per planning rules.

### 3. Aggregation Strategy Pattern

**Location**: `pydantic_evals/pydantic_evals/aggregation/` (new directory)

- `strategies.py`: Define `AggregationStrategy` Protocol and implementations
  - `MeanAggregation`: Standard mean/std/min/max
  - `RobustAggregation`: Outlier-resistant (percentile-based)
  - `BootstrapAggregation`: Confidence intervals via bootstrapping
- `hierarchical.py`: Three-level aggregation logic
  - Level 1: Per-case scores (already computed)
  - Level 2: Per-group statistics
  - Level 3: Experiment-wide metrics (cross-group variance, worst/best group)

### 4. Grouping Infrastructure

**Location**: `pydantic_evals/pydantic_evals/dataset.py` (refactor existing)

- Add `group_by` parameter to `Dataset.evaluate()` method
  - Default: `None` (all cases in single group)
  - Accept `Callable[[Case], str]` for custom grouping functions
  - Support grouping by metadata fields (e.g., `lambda c: c.metadata.get('category')`)
- Store group keys in `ReportCase` for aggregation
- Make grouping a first-class concept in the evaluation pipeline

### 5. Multi-Phase Evaluation Pipeline

**Location**: `pydantic_evals/pydantic_evals/dataset.py` (refactor `Dataset.evaluate()`)

**Phase 1: Map** (per-case evaluation)

- Run task and per-case evaluators
- Collect group keys from `group_by` function
- Produce `ReportCase` objects with group keys

**Phase 2: Partition** (group by metadata)

- Group `ReportCase` objects by group key
- Handle cases without group keys (default to `"default"` group)

**Phase 3: Reduce** (aggregate within groups)

- Apply aggregation strategy to each group (default: `MeanAggregation`)
- Compute per-group statistics (mean, std, pass rate, etc.)
- Store in new `GroupAggregate` data structure

**Phase 4: Final Reduce** (experiment-level metrics)

- Cross-group analysis (variance, worst/best group)
- Dataset-level evaluator execution
- Combine into hierarchical report

### 6. Enhanced Report Structure

**Location**: `pydantic_evals/pydantic_evals/reporting/__init__.py` (refactor existing)

- Extend `EvaluationReport` with:
  - `group_aggregates: dict[str, GroupAggregate]` (Level 2) - required field
  - `experiment_metrics: dict[str, float]` (Level 3) - required field
  - `dataset_metrics: dict[str, float]` (from dataset evaluators) - required field
- Create `GroupAggregate` class (similar to `ReportCaseAggregate` but for groups)
- Update `ReportCase` to include `group_key: str` (required, not optional)
- Extend renderer to display hierarchical results by default

### 7. Default Aggregation Strategy

**Location**: `pydantic_evals/pydantic_evals/dataset.py`

- `Dataset.evaluate()` accepts `aggregation_strategy: AggregationStrategy | None = None`
- Default to `MeanAggregation()` if not provided
- Always perform hierarchical aggregation (no opt-in needed)

## Implementation Steps

### Step 1: Rename Evaluator to PerCaseEvaluator

- Rename `Evaluator` class to `PerCaseEvaluator` in `evaluators/evaluator.py`
- Update all imports and references throughout codebase
- Update registry to use new name
- Update serialization/deserialization logic

### Step 2: Dataset Evaluator Base Class

- Create `evaluators/dataset_evaluator.py`
- Define `DatasetEvaluator` abstract base class
- Implement serialization support (`as_spec()`, `get_serialization_name()`)
- Add to evaluator registry
- Create example: `DiversityMetric` evaluator

### Step 3: Aggregation Infrastructure

- Create `aggregation/` directory
- Implement `AggregationStrategy` Protocol
- Implement `MeanAggregation`, `RobustAggregation`, `BootstrapAggregation`
- Create `HierarchicalAggregator` class
- Add unit tests

### Step 4: Grouping Support

- Add required `group_key: str` field to `ReportCase`
- Extend `Dataset.evaluate()` with `group_by` parameter (default: `None`)
- Implement partition logic in evaluation pipeline
- Update evaluation flow to always assign group keys

### Step 5: Multi-Phase Pipeline

- Refactor `Dataset.evaluate()` to explicitly separate phases
- Implement Map phase (per-case evaluation with group key assignment)
- Implement Partition phase
- Implement Reduce phase (per-group aggregation with default strategy)
- Implement Final Reduce phase (experiment-level + dataset evaluators)

### Step 6: Report Extensions

- Add `GroupAggregate` class to `reporting/__init__.py`
- Extend `EvaluationReport` with required hierarchical fields
- Update `EvaluationRenderer` to display groups by default
- Add rendering options for hierarchical view

### Step 7: Documentation & Examples

- Update all docstrings
- Add examples showing:
  - Grouping by metadata
  - Custom aggregation strategies
  - Dataset-level evaluators
  - Hierarchical report interpretation
- Document breaking changes in migration guide

## File Structure

```
pydantic_evals/
├── pydantic_evals/
│   ├── evaluators/
│   │   ├── dataset_evaluator.py  # NEW
│   │   ├── evaluator.py           # REFACTOR: rename Evaluator → PerCaseEvaluator
│   │   └── ...
│   ├── aggregation/              # NEW DIRECTORY
│   │   ├── __init__.py
│   │   ├── strategies.py         # AggregationStrategy Protocol + implementations
│   │   └── hierarchical.py       # Hierarchical aggregation logic
│   ├── dataset.py                 # REFACTOR: multi-phase pipeline
│   ├── reporting/
│   │   └── __init__.py            # REFACTOR: add GroupAggregate, hierarchical fields
│   └── ...
```

## Key Design Principles

1. **Inheritance for Evaluators**: Use base classes (not Protocols) for serialization/registry support
2. **Protocol for Strategies**: Use Protocol for aggregation strategies (swappable, no serialization needed)
3. **Hierarchical by Default**: All evaluations produce hierarchical reports (case → group → experiment)
4. **Type Safety**: Full type hints throughout, leveraging existing Generic patterns
5. **Clear Separation**: Per-case vs dataset evaluators are distinct types

## Breaking Changes

1. **`Evaluator` → `PerCaseEvaluator`**: All code using `Evaluator` must update imports
2. **`EvaluationReport` structure**: Now includes required `group_aggregates`, `experiment_metrics`, `dataset_metrics` fields
3. **`ReportCase.group_key`**: Now required field (was optional)
4. **`Dataset.evaluate()` signature**: New parameters for grouping and aggregation strategy
5. **Default behavior**: Hierarchical aggregation always performed (no opt-in)

## Testing Strategy

- Unit tests for aggregation strategies
- Unit tests for hierarchical aggregation
- Integration tests for multi-phase pipeline
- Tests for dataset evaluators
- Tests for grouping functionality
- Example-based tests demonstrating full workflow

## Migration Guide

Users will need to:

1. **Update imports**: `from pydantic_evals.evaluators import PerCaseEvaluator` (was `Evaluator`)
2. **Update report handling**: Access new `group_aggregates`, `experiment_metrics`, `dataset_metrics` fields
3. **Provide group keys**: If using grouping, ensure `group_by` function is provided
4. **Update custom evaluators**: If extending evaluators, use `PerCaseEvaluator` base class
5. **Update serialized datasets**: Re-save datasets if using custom evaluator names (registry keys may change)

### To-dos

- [ ] Rename Evaluator class to PerCaseEvaluator in evaluators/evaluator.py and update all references throughout codebase
- [ ] Create DatasetEvaluator base class in evaluators/dataset_evaluator.py with serialization support and registry integration
- [ ] Implement example DiversityMetric dataset evaluator to demonstrate usage
- [ ] Create AggregationStrategy Protocol and implement MeanAggregation, RobustAggregation, BootstrapAggregation in aggregation/strategies.py
- [ ] Implement HierarchicalAggregator class in aggregation/hierarchical.py with three-level aggregation logic
- [ ] Add required group_key field to ReportCase and group_by parameter to Dataset.evaluate() with partition logic
- [ ] Refactor Dataset.evaluate() to implement Map → Partition → Reduce → Final Reduce phases
- [ ] Add GroupAggregate class and extend EvaluationReport with required group_aggregates, experiment_metrics, dataset_metrics fields
- [ ] Update EvaluationRenderer to display hierarchical results (groups, experiment metrics) by default
- [ ] Add comprehensive tests for aggregation strategies, hierarchical aggregation, multi-phase pipeline, and dataset evaluators
- [ ] Update docstrings, add examples for grouping/aggregation/dataset evaluators, and document breaking changes in migration guide