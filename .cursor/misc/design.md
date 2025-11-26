## Main components of `pydantic_evals`

``` mermaid
graph TB
    subgraph "Test Definition"
        Case["<b>Case</b><br/>────────<br/>• name<br/>• inputs<br/>• expected_output<br/>• metadata<br/>• evaluators[]"]
        Dataset["<b>Dataset[InputsT, OutputT, MetadataT]</b><br/>────────<br/>• name<br/>• cases[]<br/>• evaluators[]<br/>• evaluate()"]
        Evaluator["<b>Evaluator</b><br/>────────<br/>• evaluate(ctx)<br/>→ bool | int | float | str<br/>→ EvaluationReason<br/>→ Mapping"]
    end
    
    subgraph "Execution Context"
        TaskFunction["<b>Your Task Function</b><br/>────────<br/>inputs → output"]
        EvalContext["<b>EvaluatorContext</b><br/>────────<br/>• name<br/>• inputs<br/>• output<br/>• expected_output<br/>• metadata<br/>• duration<br/>• span_tree<br/>• attributes: dict[str, Any]<br/>• metrics: dict[str, int | float]"]
    end
    
    subgraph "Results"
        Report["<b>EvaluationReport</b><br/>────────<br/>• name<br/>• cases[]<br/>• failures[]<br/>• experiment_metadata<br/>• trace_id, span_id<br/>• print()<br/>• averages()"]
        ReportCase["<b>ReportCase</b><br/>────────<br/>• name, inputs, output<br/>• metadata, expected_output<br/>• scores: dict[str, EvaluationResult]<br/>• labels: dict[str, EvaluationResult]<br/>• assertions: dict[str, EvaluationResult]<br/>• metrics: dict[str, int | float]<br/>• attributes: dict[str, Any]<br/>• task_duration, total_duration<br/>• trace_id, span_id<br/>• evaluator_failures[]"]
        ReportCaseFailure["<b>ReportCaseFailure</b><br/>────────<br/>• name, inputs<br/>• metadata, expected_output<br/>• error_message<br/>• error_stacktrace<br/>• trace_id, span_id"]
        EvalResult["<b>EvaluationResult</b><br/>────────<br/>• name<br/>• value<br/>• reason<br/>• source: EvaluatorSpec"]
    end
    
    
    %% Relationships - Test Definition
    Dataset -->|"contains many"| Case
    Dataset -->|"has dataset-level"| Evaluator
    Case -->|"has case-specific"| Evaluator
    
    %% Relationships - Execution Flow
    Dataset -->|"1. runs task on"| Case
    Case -->|"provides inputs to"| TaskFunction
    TaskFunction -->|"2. produces output +<br/>telemetry"| EvalContext
    Case -->|"provides expected_output +<br/>metadata"| EvalContext
    
    %% Relationships - Evaluation
    Evaluator -->|"3. called with"| EvalContext
    Evaluator -->|"4. produces"| EvalResult
    
    %% Relationships - Results
    Dataset -->|"5. returns"| Report
    Report -->|"contains successful"| ReportCase
    Report -->|"contains failed"| ReportCaseFailure
    ReportCase -->|"scores, labels, assertions<br/>contain"| EvalResult
    
    %% Styling
    classDef definition fill:#f0f8ff,stroke:#9cc5e8,stroke-width:2px
    classDef execution fill:#fff9f0,stroke:#ffcc99,stroke-width:2px
    classDef results fill:#f5fff5,stroke:#b3e6b3,stroke-width:2px
    
    class Case,Dataset,Evaluator definition
    class TaskFunction,EvalContext execution
    class Report,ReportCase,ReportCaseFailure,EvalResult results
```