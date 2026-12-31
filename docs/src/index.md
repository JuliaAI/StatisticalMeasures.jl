```@raw html
<script async defer src="https://buttons.github.io/buttons.js"></script>

<div style="display:flex;flex-wrap:wrap;align-items:center;gap:0.4em 0.6em;font-size:clamp(1.05rem, 3vw, 1.4em);font-weight:bold;margin-bottom:0.5em;">
  <a href="auto_generated_list_of_measures#aliases"
    style="color: #9558B2;">List of measures</a>
  <span style="opacity:0.5;" aria-hidden="true">|</span>
  <a href="examples_of_usage"
    style="color: #389826;">Examples</a>
</div>

<div style="color: #9558B2;font-size:clamp(1.75rem, 6.5vw, 4.5em);line-height:1.15;overflow-wrap:anywhere;">
StatisticalMeasures.jl</div>
<div style="color: #9558B2;font-size:clamp(1.1rem, 3.2vw, 1.6em);line-height:1.3;font-style:italic;margin-bottom:1em;">
Measures (metrics) for statistics and machine learning</div>
```

# Overview

This package defines common measures (metrics) for classification and regression problems
in statistics and machine learning. 

- [List of all measure aliases](@ref aliases) - Consult to quickly see if your favourite
  measure is provided.

- [The Measures](@ref) - Structured list of all measure constructors

Some multi-target measures are included, but see also [Custom multi-target
measures](@ref).

Measures with parameters (e.g., the ``L^p`` loss) are realized as callable instances of a
struct; [calling syntax](@ref calling) complies with the specification in
[StatisticalMeasuresBase.jl](https://juliaai.github.io/StatisticalMeasuresBase.jl/dev/).


In addition to the measures themselves, this package provides:

- A tool [`roc_curve`](@ref) for plotting Receiver Operator Characteristics

- A tool [`precision_recall_curve`](@ref) for plotting precision-recall curves (more
  informative alternative to `roc_curve` for unbalanced data)

- An extension module allowing measures from
  [LossFunctions.jl](https://github.com/JuliaML/LossFunctions.jl) to be used and extended
  using the same syntax as other measures. See [Using losses from LossFunctions.jl](@ref).

- A submodule `ConfusionMatrices` providing a confusion matrix type and basic
  functionality.

- A submodule `Functions` where some core measure implementations are factored out as
  pure functions.
  
