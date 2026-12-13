# -----------------------------------------------------------
# ConfusionMatrix (as a measure constructor)

struct _ConfusionMatrix{L}
    levels::Union{Vector{L},Nothing}
    perm::Union{Vector{Int},Nothing}
    rev::Union{Bool,Nothing}
    checks::Bool
    function _ConfusionMatrix(levels::Nothing, perm, rev, checks)
        perm2 = ConfusionMatrices.permutation(perm, rev, levels)
        rev2 = isnothing(perm2) ? rev : nothing
        new{Nothing}(levels, perm2, rev2, checks)
    end
    function _ConfusionMatrix(levels::Vector{L}, perm, rev, checks) where L
        perm2 = ConfusionMatrices.permutation(perm, rev, levels)
        rev2 = isnothing(perm2) ? rev : nothing
       new{L}(levels, perm2, rev2, checks)
    end
end

(m::_ConfusionMatrix)(ŷ, y) = ConfusionMatrices.confmat(
    ŷ,
    y;
    levels=m.levels,
    perm=m.perm,
    rev=m.rev,
    checks=m.checks,
)

ConfusionMatrix(; levels=nothing, perm=nothing, rev=nothing, checks=true) =
   _ConfusionMatrix(levels, perm, rev, checks) |> robust_measure |> fussy_measure
ConfusionMatrix(levels; kwargs...) = ConfusionMatrix(; levels, kwargs...)

const ConfusionMatrixType = API.FussyMeasure{
    <:API.RobustMeasure{<:_ConfusionMatrix}
}

@fix_show ConfusionMatrix::ConfusionMatrixType

# `ConfusionMatrix` inherits traits from `_ConfusionMatrix`:
@trait(
    _ConfusionMatrix,
    consumes_multiple_observations=true,
    kind_of_proxy=LearnAPI.Point(),
    observation_scitype=Union{Missing,Finite},
    orientation=Unoriented(),
    external_aggregation_mode=Sum(),
    human_name="confusion matrix",
)

register(ConfusionMatrix, "confmat", "confusion_matrix")

const ConfusionMatrixDoc = docstring(
    "ConfusionMatrix(; levels=nothing, rev=false, perm=nothing, checks=true)",
    body=
"""
See the $(ConfusionMatrices.DOC_REF).

$(ConfusionMatrices.DOC_ORDER_REQUIREMENTS)

""",
    scitype=DOC_FINITE,
    footer=
"""
$(ConfusionMatrices.DOC_OPTIONS())

$(ConfusionMatrices.DOC_OPTIMISED)

For more on the type of object returned and its interface,
see [`ConfusionMatrices.ConfusionMatrix`](@ref).

# Example

```julia

using StatisticalMeasures

y = ["a", "b", "a", "a", "b", "a", "a", "b", "b", "a"]
ŷ = ["b", "a", "a", "b", "a", "b", "b", "b", "a", "a"]

julia> cm = ConfusionMatrix()(ŷ, y)  # or `confmat((ŷ, y)`.

              ┌───────────────────────────┐
              │       Ground Truth        │
┌─────────────┼─────────────┬─────────────┤
│  Predicted  │      a      │      b      │
├─────────────┼─────────────┼─────────────┤
│      a      │      2      │      3      │
├─────────────┼─────────────┼─────────────┤
│      b      │      4      │      1      │
└─────────────┴─────────────┴─────────────┘

julia> cm("a", "b")
3
```

Core algorithm:  [`ConfusionMatrices.confmat`](@ref).
"""
)

"$ConfusionMatrixDoc"
ConfusionMatrix
"$ConfusionMatrixDoc"
const confmat = ConfusionMatrix()
"$ConfusionMatrixDoc"
const confusion_matrix =  confmat

# -------------------------------------------------------
# MisclassificationRate, MultitargetMisclassificationRate

# define both constructors:
@combination(
    MisclassificationRate() = multimeasure(!=),
    kind_of_proxy=LearnAPI.Point(),
    observation_scitype=Finite,
    orientation=Loss(),
)


# ## MisclassificationRate

# type:
const MisclassificationRateType = API.Wrapper{<:API.Wrapper{<:API.Wrapper{
    <:API.Wrapper{<:MisclassificationRateOnScalars}}}}

# make callable on confusion matrices:
(::MisclassificationRateType)(cm::ConfusionMatrices.ConfusionMatrix) =
    1.0 - ConfusionMatrices.accuracy(cm)

register(MisclassificationRate, "misclassification_rate", "mcr")

const MisclassificationRateDoc = docstring(
    "MisclassificationRate()",
    scitype=DOC_FINITE,
    body=
"""
That, is, return the proportion of predictions `ŷᵢ` that are different from the
corresponding ground truth `yᵢ`. More generally, average the specified weights over
incorrectly identified observations. Can also be called on a confusion matrix. See
[`ConfusionMatrix`](@ref).

$INVARIANT_LABEL
""",
    footer="See also [`$ConfusionMatrices.ConfusionMatrix`](@ref) and "*
        "[`ConfusionMatrix`](@ref). ",
)

"$MisclassificationRateDoc"
MisclassificationRate
"$MisclassificationRateDoc"
const misclassification_rate = MisclassificationRate()
"$MisclassificationRateDoc"
const mcr = misclassification_rate


# ## MultitargetMisclassificationRate

register(
    MultitargetMisclassificationRate,
    "multitarget_misclassification_rate",
    "multitarget_mcr",
)

const MultitargetMisclassificationRateDoc = docstring(
    "MultitargetMisclassificationRate()",
    body=DOC_MULTITARGET(MisclassificationRate),
    scitype=DOC_FINITE,
)

"$MultitargetMisclassificationRateDoc"
MultitargetMisclassificationRate
"$MultitargetMisclassificationRateDoc"
const multitarget_misclassification_rate = MultitargetMisclassificationRate()
"$MultitargetMisclassificationRateDoc"
const multitarget_mcr = multitarget_misclassification_rate


# -------------------------------------------------------------
# Accuracy, MultitargetAccuracy

# define both constructors:
@combination(
    Accuracy() = multimeasure(==),
    kind_of_proxy=LearnAPI.Point(),
    observation_scitype=Finite,
    orientation=Score(),
)

# ## # Accuracy

# type:
const AccuracyType =
    API.Wrapper{<:API.Wrapper{<:API.Wrapper{<:API.Wrapper{<:AccuracyOnScalars}}}}

# make callable on confusion matrices:
(::AccuracyType)(cm::ConfusionMatrices.ConfusionMatrix) =
    ConfusionMatrices.accuracy(cm)

register(Accuracy, "accuracy")

const AccuracyDoc = docstring(
    "Accuracy()",
    scitype=DOC_FINITE,
    body=
"""
That is, compute the proportion of predictions `ŷᵢ` that agree with the corresponding
ground truth `yᵢ`. More generally, average the specified weights over all correctly
predicted observations.  Can also be called on a confusion matrix. See
[`ConfusionMatrix`](@ref).

$INVARIANT_LABEL
""",
footer="See also [`ConfusionMatrices.ConfusionMatrix`](@ref) and "*
    "[`ConfusionMatrix`](@ref). ",
)


"$AccuracyDoc"
Accuracy
"$AccuracyDoc"
const accuracy = Accuracy()


# ## MultitargetAccuracy

register(MultitargetAccuracy, "multitarget_accuracy")

const MultitargetAccuracyDoc = docstring(
    "MultitargetAccuracy()",
    body=DOC_MULTITARGET(Accuracy),
    scitype=DOC_FINITE,
)

"$MultitargetAccuracyDoc"
MultitargetAccuracy
"$MultitargetAccuracyDoc"
const multitarget_accuracy = MultitargetAccuracy()


# -----------------------------------------------------------
# BalancedAccuracy

struct _BalancedAccuracy
    adjusted::Bool
end
BalancedAccuracy(adjusted) =
    _BalancedAccuracy(adjusted) |> robust_measure |> fussy_measure
BalancedAccuracy(; adjusted=false) = BalancedAccuracy(adjusted)

const BalancedAccuracyType = API.FussyMeasure{
    <:API.RobustMeasure{<:_BalancedAccuracy}
}

nlevels(y) = length(unique(skipmissing(y)))
nlevels(y::CategoricalArrays.CatArrOrSub) = length(CategoricalArrays.levels(y))
spread(y) = length(collect(y))/nlevels(y)
function adjust_bac(score, nlevels)
    chance = 1 / nlevels
    score -= chance
    score /= 1 - chance
end

# make callable on confusion matrices:
function (m::BalancedAccuracyType)(cm::ConfusionMatrices.ConfusionMatrix{N}) where N
    score = ConfusionMatrices.balanced_accuracy(cm)
    return m.adjusted ? adjust_bac(score, N) : score
end
function (m::_BalancedAccuracy)(ŷ, y, weights=nothing)
    # we need `spread` below because of the way `Accuracy` handles class
    # weights (it has aggregation mode `Mean()` but we want `IMean()` here).
    balancing_class_weights = if isnothing(weights)
        ypure = skipmissing(y)
        # use of `LittleDict` here gives an abstract type, but class weights must have
        # `<:Real` values:
        Dict(c => spread(ypure)/sum(ypure .== c) for c in unique(ypure)) |> freeze
    else # following sklearn
        ypure, weights_pure = API.skipinvalid(y, weights, skipnan=false)
        # use of `LittleDict` here gives an abstract type, but class weights must have
        # `<:Real` values:
        Dict(c => spread(y)/sum(weights_pure[ypure .== c]) for c in unique(ypure)) |>
            freeze
    end
    score = Accuracy()(ŷ, y, weights, balancing_class_weights)
    return m.adjusted ? adjust_bac(score, nlevels(y)) : score
end

@fix_show BalancedAccuracy::BalancedAccuracyType

# `BalancedAccuracy` inherits traits from `_BalancedAccuracy`:
@trait(
    _BalancedAccuracy,
    consumes_multiple_observations=true,
    kind_of_proxy=LearnAPI.Point(),
    observation_scitype=Union{Missing,Finite},
    supports_weights=true,
    orientation=Score(),
    human_name="balanced accuracy",
)

register(
    BalancedAccuracy,
    "balanced_accuracy",
    "bacc",
    "bac",
    "probability_of_correct_classification",
)

const BalancedAccuracyDoc = docstring(
    "BalancedAccuracy(; adjusted=false)",
    body=
"""
This is a variation of [`Accuracy`](@ref) compensating for class imbalance.
See [https://en.wikipedia.org/wiki/Precision_and_recall#Imbalanced_data](https://en.wikipedia.org/wiki/Precision_and_recall#Imbalanced_data).

Setting `adjusted=true` rescales the score in the way prescribed in [L. Mosley
(2013)](https://lib.dr.iastate.edu/etd/13537/): A balanced approach to the multi-class
imbalance problem. PhD thesis, Iowa State University. In the binary case, the adjusted
balanced accuracy is also known as *Youden’s J statistic*, or *informedness*.

Can also be called on a confusion matrix. See [`ConfusionMatrix`](@ref).

$INVARIANT_LABEL
""",
scitype=DOC_FINITE)

"$BalancedAccuracyDoc"
BalancedAccuracy
"$BalancedAccuracyDoc"
const bac = BalancedAccuracy()
"$BalancedAccuracyDoc"
const balanced_accuracy = bac
"$BalancedAccuracyDoc"
const bacc = bac

# ---------------------------------------------------
# Kappa

# type for unrobust measure without argument checks:
struct _Kappa  end

(::_Kappa)(cm::ConfusionMatrices.ConfusionMatrix) =
    ConfusionMatrices.kappa(cm)
(measure::_Kappa)(yhat, y) =
    measure(ConfusionMatrices.confmat(yhat, y))

# constructor for wrapped measure:
Kappa() = API.fussy_measure(API.robust_measure(_Kappa()))

# supertype for measures so-constructed:
const KappaType = API.FussyMeasure{<:API.RobustMeasure{<:_Kappa}}

# Allow callable on confusion matrices:
(measure::KappaType)(cm::ConfusionMatrices.ConfusionMatrix) =
        ConfusionMatrices.kappa(cm)

# these traits will be inherited by `Kappa`:
@trait(
    _Kappa,
    consumes_multiple_observations=true,
    kind_of_proxy=LearnAPI.Point(),
    observation_scitype=Union{Missing,Finite},
    supports_weights=true,
    orientation=Score(),
    human_name = "Cohen's κ",
)

# friendly show method:
@fix_show Kappa::KappaType

register(Kappa, "kappa")

const KappaDoc = docstring(
    "Kappa()",
    scitype=DOC_FINITE,
    body=
"""
For details, see the [Cohen's κ](https://en.wikipedia.org/wiki/Cohen%27s_kappa) Wikipedia
article. Can also be called on confusion matrices. See
[`ConfusionMatrix`](@ref).

$INVARIANT_LABEL
""",
    footer="See also [`$ConfusionMatrices.ConfusionMatrix`](@ref) and "*
        "[`ConfusionMatrix`](@ref). \n\nCore algorithm: [`Functions.kappa`](@ref)",
)

"$KappaDoc"
Kappa
"$KappaDoc"
const kappa = Kappa()

# ---------------------------------------------------
# RandIndex

struct _RandIndex end

# Unordered pair counts shared by the pair-counting clustering measures: all pairs, pairs
# in the same cluster of `yhat`, of `y`, and of both.
function _pair_counts(yhat, y)
    pair_count(count) = count * (count - 1.0) / 2

    yhat, y = API.skipinvalid(yhat, y; skipnan=false)

    total_pairs = pair_count(length(y))
    same_yhat = sum(pair_count, values(countmap(yhat)); init=0.0)
    same_y = sum(pair_count, values(countmap(y)); init=0.0)
    same_both = sum(pair_count, values(countmap(zip(yhat, y))); init=0.0)

    return total_pairs, same_yhat, same_y, same_both
end

function (::_RandIndex)(yhat, y)
    total_pairs, same_yhat, same_y, same_both = _pair_counts(yhat, y)
    return (total_pairs - same_yhat - same_y + 2same_both) / total_pairs
end

RandIndex() = API.fussy_measure(API.robust_measure(_RandIndex()))

const RandIndexType = API.FussyMeasure{<:API.RobustMeasure{<:_RandIndex}}

# Cluster labels in `yhat` and `y` have independent categorical pools.
function API.call(measure::RandIndexType, yhat, y, weight_args...)
    API.check_numobs(yhat, y)
    API.check_weight_support(measure, weight_args...)
    return getfield(measure, :atom)(yhat, y, weight_args...)
end

@trait(
    _RandIndex,
    consumes_multiple_observations=true,
    kind_of_proxy=LearnAPI.LabelAmbiguous(),
    observation_scitype=Union{Missing,Finite},
    orientation=Score(),
    human_name="Rand index",
)

@fix_show RandIndex::RandIndexType

register(RandIndex, "rand_index")

const RandIndexDoc = docstring(
    "RandIndex()",
    scitype=DOC_FINITE,
    body=
"""
Computes the proportion of pairs of observations on which two clusterings agree. Two
clusterings agree on a pair when both assign its observations to the same cluster or both
assign them to different clusters. The result is invariant to cluster relabeling.
""",
)

"$RandIndexDoc"
RandIndex
"$RandIndexDoc"
const rand_index = RandIndex()

# ---------------------------------------------------
# AdjustedRandIndex

struct _AdjustedRandIndex end

function (::_AdjustedRandIndex)(yhat, y)
    total_pairs, same_yhat, same_y, same_both = _pair_counts(yhat, y)

    # Identical partitions. This also catches the 0/0 cases (both clusterings a single
    # cluster, both all singletons, fewer than two observations), scored 1 as in
    # scikit-learn.
    same_yhat == same_y == same_both && return 1.0

    expected = same_yhat * same_y / total_pairs
    return (same_both - expected) / ((same_yhat + same_y) / 2 - expected)
end

AdjustedRandIndex() = API.fussy_measure(API.robust_measure(_AdjustedRandIndex()))

const AdjustedRandIndexType =
    API.FussyMeasure{<:API.RobustMeasure{<:_AdjustedRandIndex}}

# Cluster labels in `yhat` and `y` have independent categorical pools.
function API.call(measure::AdjustedRandIndexType, yhat, y, weight_args...)
    API.check_numobs(yhat, y)
    API.check_weight_support(measure, weight_args...)
    return getfield(measure, :atom)(yhat, y, weight_args...)
end

@trait(
    _AdjustedRandIndex,
    consumes_multiple_observations=true,
    kind_of_proxy=LearnAPI.LabelAmbiguous(),
    observation_scitype=Union{Missing,Finite},
    orientation=Score(),
    human_name="adjusted Rand index",
)

@fix_show AdjustedRandIndex::AdjustedRandIndexType

register(AdjustedRandIndex, "adjusted_rand_index")

const AdjustedRandIndexDoc = docstring(
    "AdjustedRandIndex()",
    scitype=DOC_FINITE,
    body=
"""
Computes the Hubert & Arabie adjusted Rand index, the [`RandIndex`](@ref) corrected for the
agreement expected by chance between two clusterings. It is 1 for identical clusterings,
close to 0 for independent ones, and can be negative. The result is invariant to cluster
relabeling. In the degenerate cases where the index is undefined, such as both clusterings
putting every observation in a single cluster, or both putting each observation in its own
cluster, 1 is returned, as in scikit-learn.

Reference: L. Hubert and P. Arabie (1985), Comparing partitions, *Journal of
Classification* 2, 193–218.
""",
)

"$AdjustedRandIndexDoc"
AdjustedRandIndex
"$AdjustedRandIndexDoc"
const adjusted_rand_index = AdjustedRandIndex()

# ---------------------------------------------------
# HubertIndex

struct _HubertIndex end

# Unlike the adjusted index this needs no degenerate case: the denominator vanishes only
# when there are fewer than two observations, where `rand_index` is undefined too.
function (::_HubertIndex)(yhat, y)
    total_pairs, same_yhat, same_y, same_both = _pair_counts(yhat, y)
    agreeing_pairs = total_pairs - same_yhat - same_y + 2same_both
    return (2agreeing_pairs - total_pairs) / total_pairs
end

HubertIndex() = API.fussy_measure(API.robust_measure(_HubertIndex()))

const HubertIndexType = API.FussyMeasure{<:API.RobustMeasure{<:_HubertIndex}}

# Cluster labels in `yhat` and `y` have independent categorical pools.
function API.call(measure::HubertIndexType, yhat, y, weight_args...)
    API.check_numobs(yhat, y)
    API.check_weight_support(measure, weight_args...)
    return getfield(measure, :atom)(yhat, y, weight_args...)
end

@trait(
    _HubertIndex,
    consumes_multiple_observations=true,
    kind_of_proxy=LearnAPI.LabelAmbiguous(),
    observation_scitype=Union{Missing,Finite},
    orientation=Score(),
    human_name="Hubert's index",
)

@fix_show HubertIndex::HubertIndexType

register(HubertIndex, "hubert_index")

const HubertIndexDoc = docstring(
    "HubertIndex()",
    scitype=DOC_FINITE,
    body=
"""
Computes the proportion of pairs of observations on which two clusterings agree, less the
proportion on which they disagree. Two clusterings agree on a pair when both assign its
observations to the same cluster or both assign them to different clusters. The result is
`2r - 1` for `r` the [`RandIndex`](@ref), so it is 1 for identical clusterings, -1 when
the clusterings disagree on every pair, and invariant to cluster relabeling.

Reference: L. Hubert (1977), Nominal scale response agreement as a generalized
correlation, *British Journal of Mathematical and Statistical Psychology* 30, 98–103.
""",
)

"$HubertIndexDoc"
HubertIndex
"$HubertIndexDoc"
const hubert_index = HubertIndex()

# ---------------------------------------------------
# VariationOfInformation

struct _VariationOfInformation end

# Shannon entropies, in nats, shared by the information-theoretic clustering measures: of
# the `yhat` clustering, of the `y` clustering, and of the two taken jointly. The counts
# are sorted so that the entropies depend only on the cluster sizes, which makes
# invariance to cluster relabeling exact rather than approximate.
function _label_entropies(yhat, y)
    yhat, y = API.skipinvalid(yhat, y; skipnan=false)

    n = length(y)
    label_entropy(labels) = entropy(sort!(collect(values(countmap(labels)))) / n)

    return label_entropy(yhat), label_entropy(y), label_entropy(zip(yhat, y))
end

function (::_VariationOfInformation)(yhat, y)
    entropy_yhat, entropy_y, entropy_joint = _label_entropies(yhat, y)
    return 2entropy_joint - entropy_yhat - entropy_y
end

VariationOfInformation() =
    API.fussy_measure(API.robust_measure(_VariationOfInformation()))

const VariationOfInformationType =
    API.FussyMeasure{<:API.RobustMeasure{<:_VariationOfInformation}}

@trait(
    _VariationOfInformation,
    consumes_multiple_observations=true,
    kind_of_proxy=LearnAPI.LabelAmbiguous(),
    observation_scitype=Union{Missing,Finite},
    orientation=Loss(),
    human_name="variation of information",
)

@fix_show VariationOfInformation::VariationOfInformationType

register(VariationOfInformation, "variation_of_information")

const VariationOfInformationDoc = docstring(
    "VariationOfInformation()",
    scitype=DOC_FINITE,
    body=
"""
Computes the variation of information between two clusterings, the sum of the conditional
entropies ``H(y|ŷ)`` and ``H(ŷ|y)``, measured in nats. It is 0 for identical clusterings,
grows as they share less information, and is invariant to cluster relabeling. Unlike most
clustering measures, such as [`RandIndex()`](@ref), the variation of information is a
distance rather than an agreement score: it is a metric on partitions, and it is
unbounded above, although it never exceeds the logarithm of the number of observations.

Reference: M. Meilă (2003), Comparing clusterings by the variation of information,
*Learning Theory and Kernel Machines*, Lecture Notes in Computer Science 2777, 173–187.
""",
)

"$VariationOfInformationDoc"
VariationOfInformation
"$VariationOfInformationDoc"
const variation_of_information = VariationOfInformation()

# ---------------------------------------------------
# VMeasure

struct _VMeasure{T<:Real}
    beta::T
end

function (measure::_VMeasure)(yhat, y)
    entropy_yhat, entropy_y, entropy_joint = _label_entropies(yhat, y)
    information = entropy_yhat + entropy_y - entropy_joint

    # A component whose conditioning entropy vanishes is 1, as in scikit-learn and
    # Clustering.jl: a single class in `y` is trivially homogeneous, and a single cluster
    # in `yhat` trivially gathers each class in one place.
    homogeneity = iszero(entropy_y) ? 1.0 : information / entropy_y
    completeness = iszero(entropy_yhat) ? 1.0 : information / entropy_yhat

    # Clusterings sharing no information, where both components vanish, score 0 as in
    # scikit-learn, rather than 0/0.
    iszero(homogeneity + completeness) && return 0.0

    beta = measure.beta
    return (1 + beta) * homogeneity * completeness /
        (beta * homogeneity + completeness)
end

VMeasure(beta) = _VMeasure(beta) |> API.robust_measure |> API.fussy_measure
VMeasure(; β=1.0, beta=β) = VMeasure(beta)

const VMeasureType = API.FussyMeasure{<:API.RobustMeasure{<:_VMeasure}}

@trait(
    _VMeasure,
    consumes_multiple_observations=true,
    kind_of_proxy=LearnAPI.LabelAmbiguous(),
    observation_scitype=Union{Missing,Finite},
    orientation=Score(),
    human_name="V-measure",
)

@fix_show VMeasure::VMeasureType

register(VMeasure, "v_measure")

const VMeasureDoc = docstring(
    "VMeasure(; beta=1.0)",
    scitype=DOC_FINITE,
    body=
"""
Computes the V-measure between two clusterings, the weighted harmonic mean of
*homogeneity*, the degree to which each cluster of `ŷ` draws its observations from a
single class of `y`, and *completeness*, the degree to which each class of `y` is gathered
into a single cluster of `ŷ`. Both components are normalized to ``[0, 1]``, so the
result is 1 for identical clusterings and 0 for clusterings sharing no information, and it
is invariant to cluster relabeling. Choose `beta > 1` to weight completeness more
strongly, `beta < 1` to weight homogeneity more strongly. For `beta = 1` the measure is
symmetric in its arguments and coincides with the [`MutualInformation`](@ref) normalized
by the mean of the two entropies.

Reference: A. Rosenberg and J. Hirschberg (2007), V-measure: a conditional entropy-based
external cluster evaluation measure, *Proceedings of the 2007 Joint Conference on
EMNLP-CoNLL*, 410–420.
""",
)

"$VMeasureDoc"
VMeasure
"$VMeasureDoc"
const v_measure = VMeasure()

# ---------------------------------------------------
# MutualInformation

struct _MutualInformation end

function (::_MutualInformation)(yhat, y)
    entropy_yhat, entropy_y, entropy_joint = _label_entropies(yhat, y)
    return entropy_yhat + entropy_y - entropy_joint
end

MutualInformation() = API.fussy_measure(API.robust_measure(_MutualInformation()))

const MutualInformationType = API.FussyMeasure{<:API.RobustMeasure{<:_MutualInformation}}

@trait(
    _MutualInformation,
    consumes_multiple_observations=true,
    kind_of_proxy=LearnAPI.LabelAmbiguous(),
    observation_scitype=Union{Missing,Finite},
    orientation=Score(),
    human_name="mutual information",
)

@fix_show MutualInformation::MutualInformationType

register(MutualInformation, "mutual_information")

const MutualInformationDoc = docstring(
    "MutualInformation()",
    scitype=DOC_FINITE,
    body=
"""
Computes the mutual information between two clusterings, ``H(ŷ) + H(y) - H(ŷ, y)``,
measured in nats. It is 0 when the clusterings share no information, grows with how much
one says about the other, and is invariant to cluster relabeling. It is not normalized: for
identical clusterings it is the entropy of the clustering itself rather than 1. For a
normalized variant, see [`VMeasure`](@ref).
""",
)

"$MutualInformationDoc"
MutualInformation
"$MutualInformationDoc"
const mutual_information = MutualInformation()

# ---------------------------------------------------
# shared `call` for the entropy-based clustering measures

const EntropyClusteringMeasureType =
    Union{VariationOfInformationType,VMeasureType,MutualInformationType}

# Cluster labels in `yhat` and `y` have independent categorical pools.
function API.call(measure::EntropyClusteringMeasureType, yhat, y, weight_args...)
    API.check_numobs(yhat, y)
    API.check_weight_support(measure, weight_args...)
    return getfield(measure, :atom)(yhat, y, weight_args...)
end
# ---------------------------------------------------
# MirkinIndex

struct _MirkinIndex
    normalize::Bool
end

function (measure::_MirkinIndex)(yhat, y)
    total_pairs, same_yhat, same_y, same_both = _pair_counts(yhat, y)
    disagreements = same_yhat + same_y - 2 * same_both
    if measure.normalize
        return disagreements / total_pairs
    end

    return 2 * disagreements
end

MirkinIndex(; normalize=false) =
    API.fussy_measure(API.robust_measure(_MirkinIndex(normalize)))

const MirkinIndexType =
    API.FussyMeasure{<:API.RobustMeasure{<:_MirkinIndex}}

# Cluster labels in `yhat` and `y` have independent categorical pools.
function API.call(measure::MirkinIndexType, yhat, y, weight_args...)
    API.check_numobs(yhat, y)
    API.check_weight_support(measure, weight_args...)
    return getfield(measure, :atom)(yhat, y, weight_args...)
end

@trait(
    _MirkinIndex,
    consumes_multiple_observations=true,
    kind_of_proxy=LearnAPI.LabelAmbiguous(),
    observation_scitype=Union{Missing,Finite},
    orientation=Loss(),
    human_name="Mirkin's index",
)

@fix_show MirkinIndex::MirkinIndexType

register(MirkinIndex, "mirkin_index")

const MirkinIndexDoc = docstring(
    "MirkinIndex(; normalize=false)",
    scitype=DOC_FINITE,
    body=
"""
Computes the Mirkin index, which is twice the number of pairs of observations
that are assigned to the same cluster in one clustering and different clusters
in the other. The result is zero for identical clusterings and is invariant to
cluster relabeling.

Setting `normalize=true` returns the proportion of disagreeing pairs,
equivalent to `1 - RandIndex()`.

Parameters:
- `normalize=false`: Returns the original, unnormalized Mirkin index.
- `normalize=true`: Returns the proportion of disagreeing pairs,
  equivalent to `1 - RandIndex()`.

Reference:
M. Meilă (2007). Comparing clusterings—an information based distance.
Journal of Multivariate Analysis, 98(5), 873-895.
https://doi.org/10.1016/j.jmva.2006.11.013
""",
)

"$MirkinIndexDoc"
MirkinIndex
"$MirkinIndexDoc"
const mirkin_index = MirkinIndex()
# ------------------------------------------------------------------
# MatthewsCorrelation

struct _MatthewsCorrelation  end

(::_MatthewsCorrelation)(cm::ConfusionMatrices.ConfusionMatrix) =
    ConfusionMatrices.matthews_correlation(cm)
(measure::_MatthewsCorrelation)(yhat, y) =
    measure(ConfusionMatrices.confmat(yhat, y))

# constructor for wrapped measure:
MatthewsCorrelation() = _MatthewsCorrelation() |> API.robust_measure |> API.fussy_measure

# supertype for measures so-constructed:
const MatthewsCorrelationType = API.FussyMeasure{
    <:API.RobustMeasure{<:_MatthewsCorrelation}
}

# Allow callable on confusion matrices:
(measure::MatthewsCorrelationType)(cm::ConfusionMatrices.ConfusionMatrix) =
        ConfusionMatrices.matthews_correlation(cm)

# these traits will be inherited by `MatthewsCorrelation`:
@trait(
    _MatthewsCorrelation,
    consumes_multiple_observations=true,
    kind_of_proxy=LearnAPI.Point(),
    observation_scitype=Union{Missing,Finite},
    orientation=Score(),
    human_name = "Matthew's correlation",
)

# friendly show method:
@fix_show MatthewsCorrelation::MatthewsCorrelationType

register(MatthewsCorrelation, "matthews_correlation", "mcc")

const MatthewsCorrelationDoc = docstring(
    "MatthewsCorrelation()",
    scitype=DOC_FINITE,
    body=
"""
See the [Wikipedia *Matthew's Correlation*
page](https://en.wikipedia.org/wiki/Matthews_correlation_coefficient).
Can also be called on confusion matrices.  See
[`ConfusionMatrix`](@ref).

$INVARIANT_LABEL
""",
    footer="See also [`$ConfusionMatrices.ConfusionMatrix`](@ref) and "*
        "[`ConfusionMatrix`](@ref).\n\nCore algorithm: [`Functions.matthews_correlation`](@ref)",
)

"$MatthewsCorrelationDoc"
MatthewsCorrelation
"$MatthewsCorrelationDoc"
const mcc = MatthewsCorrelation()
"$MatthewsCorrelationDoc"
const matthews_correlation = mcc


# ==========================================================================
# DETERMINISTIC BINARY PREDICTIONS - ORDER DEPENDENT

const ERR_NONBINARY_LEVELS = ArgumentError(
    "For a binary measure, the number of levels must be two. "
)

# ## multi-class helpers

# wrap `per_class_vector` as dictionary, getting keys from levels of confusion matrix
# `cm`:
dict(per_class_vector, cm) = LittleDict(
    # need `Tuple` here instead of `freeze`, because of
    # https://github.com/JuliaCollections/OrderedCollections.jl/issues/104
    Tuple(ConfusionMatrices.levels(cm)),
    Tuple(per_class_vector),
)

# transform a dict keyed on classes to a vector, using levels of confusion matrix `cm`:
vector(dict, cm) = [dict[c] for c in ConfusionMatrices.levels(cm)]


# ---------------------------------------------------
# FScore

# type for unrobust measure without argument checks:
struct _FScore{T<:Number,L}
    beta::T
    levels::Union{Vector{L},Nothing}
    rev::Union{Bool,Nothing}
    checks::Bool
    function _FScore(beta::T, levels::Nothing, rev, checks) where T
        isnothing(levels) || length(levels) == 2 || throw(ERR_NONBINARY_LEVELS)
        new{T,Nothing}(beta, levels, rev, checks)
    end
    function _FScore(beta::T, levels::Vector{L}, rev, checks) where {T,L}
        isnothing(levels) || length(levels) == 2 || throw(ERR_NONBINARY_LEVELS)
        new{T,L}(beta, levels, rev, checks)
    end
end

(measure::_FScore)(cm::ConfusionMatrices.ConfusionMatrix) =
    ConfusionMatrices.fscore(cm, measure.beta)
(measure::_FScore)(yhat, y) =
    measure(ConfusionMatrices.confmat(
        yhat,
        y;
        levels=measure.levels,
        rev=measure.rev,
        checks=measure.checks,
    ))

# constructor for wrapped measure:
FScore(beta; levels=nothing, rev=nothing, checks=true) =
    _FScore(beta, levels, rev, checks) |> API.robust_measure |> API.fussy_measure
FScore(; β=1.0, beta=β, kwargs...) = FScore(beta; kwargs...)

# supertype for measures so-constructed:
const FScoreType = API.FussyMeasure{<:API.RobustMeasure{<:_FScore}}

# Allow callable on confusion matrices:
(measure::FScoreType)(cm::ConfusionMatrices.ConfusionMatrix) =
        ConfusionMatrices.fscore(cm, measure.beta)

# these traits will be inherited by `FScore`:
@trait(
    _FScore,
    consumes_multiple_observations=true,
    kind_of_proxy=LearnAPI.Point(),
    observation_scitype=Union{Missing,OrderedFactor{2}},
    orientation=Score(),
    human_name = "``F_β`` score",
)

# friendly show method:
@fix_show FScore::FScoreType

register(FScore, "f1score")

const FScoreDoc = docstring(
    "FScore(; beta=1.0, levels=nothing, rev=nothing, checks=true)",
    scitype=DOC_ORDERED_FACTOR_BINARY,
    body=
"""
This is the one-parameter generalization, ``F_β``, of the ``F``-measure or balanced
``F``-score. Choose `beta=β` in the range ``[0,∞]``, using `beta > 1` to emphasize recall
([`TruePositiveRate`](@ref)) over precision ([`PositivePredictiveValue`](@ref)). When
`beta = 1`, the score is the harmonic mean of precision and recall. See the [*F1 score*
Wikipedia page](https://en.wikipedia.org/wiki/F-score) for details.

If ordering classes (levels) on the basis of the eltype of `y`, then the *second* level is
the "positive" class. To reverse roles, specify `rev=true`.

$(ConfusionMatrices.DOC_OPTIMISED)

`FScore` mesaures can also be called on a confusion matrix.  See
[`ConfusionMatrix`](@ref).

$(ConfusionMatrices.DOC_OPTIONS(binary=true))
""",
    footer="See also [`$ConfusionMatrices.ConfusionMatrix`](@ref) and "*
        "[`ConfusionMatrix`](@ref).\n\nCore algorithm: [`Functions.fscore`](@ref) ",
)

"$FScoreDoc"
FScore
"$FScoreDoc"
const f1score = FScore()

# ---------------------------------------------------
# TruePositive and its cousins

const TRUE_POSITIVE_AND_COUSINS =
    (:TruePositive, :TrueNegative, :FalsePositive, :FalseNegative,
     :TruePositiveRate, :TrueNegativeRate, :FalsePositiveRate,
     :FalseNegativeRate, :FalseDiscoveryRate, :PositivePredictiveValue,
     :NegativePredictiveValue)

const ORIENTATION_GIVEN_MEASURE = Dict(
    :TruePositive => Score(),
    :TrueNegative => Score(),
    :FalsePositive => Loss(),
    :FalseNegative => Loss(),
    :TruePositiveRate => Score(),
    :TrueNegativeRate => Score(),
    :FalsePositiveRate => Loss(),
    :FalseNegativeRate => Loss(),
    :FalseDiscoveryRate => Loss(),
    :PositivePredictiveValue => Score(),
    :NegativePredictiveValue => Score(),
)

const MODE_GIVEN_MEASURE = Dict(
    :TruePositive => Sum(),
    :TrueNegative => Sum(),
    :FalsePositive => Sum(),
    :FalseNegative => Sum(),
    :TruePositiveRate => Mean(),
    :TrueNegativeRate => Mean(),
    :FalsePositiveRate => Mean(),
    :FalseNegativeRate => Mean(),
    :FalseDiscoveryRate => Mean(),
    :PositivePredictiveValue => Mean(),
    :NegativePredictiveValue => Mean(),
)

const NAME_GIVEN_MEASURE = Dict(
    :TruePositive => "true positive count",
    :TrueNegative => "true negative count",
    :FalsePositive => "false positive count",
    :FalseNegative => "false negative count",
    :TruePositiveRate => "true positive rate",
    :TrueNegativeRate => "true negative rate",
    :FalsePositiveRate => "false positive rate",
    :FalseNegativeRate => "false negative rate",
    :FalseDiscoveryRate => "false discovery rate",
    :PositivePredictiveValue => "positive predictive value",
    :NegativePredictiveValue => "negative predictive value",
)

const ALIASES_GIVEN_MEASURE = Dict(
    :TruePositive => [:true_positive, :truepositive],
    :TrueNegative => [:true_negative, :truenegative],
    :FalsePositive => [:false_positive, :falsepositive],
    :FalseNegative => [:false_negative, :falsenegative],
    :TruePositiveRate => [
        :true_positive_rate,
        :truepositive_rate,
        :tpr,
        :sensitivity,
        :recall,
        :hit_rate,
    ],
    :TrueNegativeRate => [
        :true_negative_rate,
        :truenegative_rate,
        :tnr,
        :specificity,
        :selectivity,
    ],
    :FalsePositiveRate => [:false_positive_rate, :falsepositive_rate, :fpr, :fallout],
    :FalseNegativeRate => [
        :false_negative_rate,
        :falsenegative_rate,
        :fnr,
        :miss_rate,
    ],
    :FalseDiscoveryRate => [:false_discovery_rate, :falsediscovery_rate, :fdr],
    :PositivePredictiveValue => [
        :positive_predictive_value,
        :ppv,
        :positivepredictive_value,
        :precision,
    ],
    :NegativePredictiveValue => [
        :negative_predictive_value,
        :negativepredictive_value,
        :npv,
    ],
)

for Measure in TRUE_POSITIVE_AND_COUSINS

    let Measure_str = string(Measure),
        _Measure = "_$Measure" |> Symbol,
        MeasureType = "$(Measure)Type" |> Symbol,
        MeasureDoc = "$(Measure)Doc" |> Symbol,
        f = snakecase(Measure),
        f_str = string(f),
        orientation = ORIENTATION_GIVEN_MEASURE[Measure],
        aliases = string.(ALIASES_GIVEN_MEASURE[Measure]),
        mode = MODE_GIVEN_MEASURE[Measure],
        name = NAME_GIVEN_MEASURE[Measure],
        program = quote end

        quote
            # type for unrobust measure without argument checks:
            struct $_Measure{L}
                levels::Union{Vector{L},Nothing}
                rev::Union{Bool,Nothing}
                checks::Bool
                function $_Measure(levels::Nothing, rev, checks)
                    isnothing(levels) || length(levels) == 2 || throw(ERR_NONBINARY_LEVELS)
                    new{Nothing}(levels, rev, checks)
                end
                function $_Measure(levels::Vector{L}, rev, checks) where L
                    isnothing(levels) || length(levels) == 2 || throw(ERR_NONBINARY_LEVELS)
                    new{L}(levels, rev, checks)
                end
            end

            (measure::$_Measure)(cm::ConfusionMatrices.ConfusionMatrix) =
                ConfusionMatrices.$f(cm)
            (measure::$_Measure)(yhat, y) =
                measure(ConfusionMatrices.confmat(
                    yhat,
                    y;
                    levels=measure.levels,
                    rev=measure.rev,
                    checks=measure.checks,
                ))

            # constructor for wrapped measure:
            global $Measure(;levels=nothing, rev=nothing, checks=true) =
                $_Measure(levels, rev, checks) |> API.robust_measure |> API.fussy_measure

            # supertype for measures so-constructed:
            global $MeasureType = API.FussyMeasure{<:API.RobustMeasure{<:$_Measure}}

            # Allow callable on confusion matrices:
            (measure::$MeasureType)(cm::ConfusionMatrices.ConfusionMatrix) =
                API.unwrap(API.unwrap(measure))(cm)

            # these traits will be inherited by `$Measure`:
            @trait(
                $_Measure,
                consumes_multiple_observations=true,
                kind_of_proxy=LearnAPI.Point(),
                observation_scitype=Union{Missing,OrderedFactor{2}},
                orientation=$orientation,
                human_name=$name,
                external_aggregation_mode=$mode,
            )

            # friendly show method:
            @fix_show $Measure::$MeasureType

            register($Measure, $(aliases...))

            $MeasureDoc = docstring(
                $Measure_str*"(; levels=nothing, rev=nothing, checks=true)",
                scitype=DOC_ORDERED_FACTOR_BINARY,
                body=
                    """
                    When ordering classes (levels) on the basis of the eltype of `y`, the
                    *second* level is the "positive" class. To reverse roles, specify
                    `rev=true`.

                    $(ConfusionMatrices.DOC_OPTIMISED)

                    `m` can also be called on a confusion matrix. See
                    [`ConfusionMatrix`](@ref).

                    $(ConfusionMatrices.DOC_OPTIONS(binary=true))
                    """,
                footer="See also [`Multiclass$($Measure)`](@ref), "*
                    "[`$ConfusionMatrices.ConfusionMatrix`](@ref) and "*
                    "[`ConfusionMatrix`](@ref).\n\nCore algorithm: [`Functions.$($f_str)`](@ref)",

            )

            "$($MeasureDoc)"
            $Measure

        end |> eval

        # define aliases:
        for alias in Symbol.(aliases)
            push!(
                program.args,
                quote
                    "$($MeasureDoc)"
                    const $alias = ($Measure)()
                end,
            )
        end
        eval(program)
    end
end


# ---------------------------------------------------
# MulticlassTruePositive, MulticlassTrueNegative,
# MulticlassFalsePositive, MulticlassFalseNegative

for Measure in [
    :MulticlassTruePositive,
    :MulticlassTrueNegative,
    :MulticlassFalsePositive,
    :MulticlassFalseNegative,
    ]

    let Measure_str = string(Measure),
        BinaryMeasure_str = split(string(Measure), "Multiclass") |> last,
        BinaryMeasure = Symbol(BinaryMeasure_str),
        _Measure = "_$Measure" |> Symbol,
        MeasureType = "$(Measure)Type" |> Symbol,
        MeasureDoc = "$(Measure)Doc" |> Symbol,
        f = snakecase(Measure),
        f_str = string(f),
        orientation = ORIENTATION_GIVEN_MEASURE[BinaryMeasure],
        aliases = map(ALIASES_GIVEN_MEASURE[BinaryMeasure]) do alias
            "multiclass_$alias"
        end,
        mode = MODE_GIVEN_MEASURE[BinaryMeasure],
        name = "multi-class "*NAME_GIVEN_MEASURE[BinaryMeasure],
        program = quote end

        quote
            # type for unrobust measure without argument checks:
            struct $_Measure{
                R<:Union{Vector,LittleDict}, # return type
                L, # level type
                }
                return_type::Type{R}
                levels::Union{Nothing,Vector{L}}
                perm::Union{Nothing,Vector{Int}}
                rev::Union{Nothing,Bool}
                checks::Bool
                function $_Measure(
                    return_type::Type{R},
                    levels::Nothing,
                    perm,
                    rev,
                    checks,
                    ) where R
                    perm2 = ConfusionMatrices.permutation(perm, rev, levels)
                    rev2 = isnothing(perm2) ? rev : nothing
                    new{R,Nothing}(return_type, levels, perm2, rev2, checks)
                end
                function $_Measure(
                    return_type::Type{R},
                    levels::AbstractVector{L},
                    perm,
                    rev,
                    checks,
                    ) where {R,L}
                    perm2 = ConfusionMatrices.permutation(perm, rev, levels)
                    rev2 = isnothing(perm2) ? rev : nothing
                    new{R,L}(return_type, levels, perm2, rev2, checks)
                end
            end

            (measure::$_Measure{Vector})(
                cm::ConfusionMatrices.ConfusionMatrix,
            ) = ConfusionMatrices.$f(cm)
            (measure::$_Measure{LittleDict})(
                cm::ConfusionMatrices.ConfusionMatrix,
            ) = dict(ConfusionMatrices.$f(cm), cm)
            (measure::$_Measure)(yhat, y) =
                measure(ConfusionMatrices.confmat(
                    yhat,
                    y;
                    levels=measure.levels,
                    perm=measure.perm,
                    rev=measure.rev,
                    checks=measure.checks,
                ))

            # constructor for wrapped measure:
            global $Measure(;
                     return_type=LittleDict,
                     levels=nothing,
                     perm=nothing,
                     rev=nothing,
                     checks=true,
                     ) = $_Measure(
                         return_type,
                         levels,
                         perm,
                         rev,
                         checks,
                     ) |> API.robust_measure |> API.fussy_measure

            # supertype for measures so-constructed:
            $MeasureType = API.FussyMeasure{<:API.RobustMeasure{<:$_Measure}}

            # Allow callable on confusion matrices:
            (measure::$MeasureType)(cm::ConfusionMatrices.ConfusionMatrix) =
                (API.unwrap(API.unwrap(measure)))(cm)

            # these traits will be inherited by `$Measure`:
            @trait(
                $_Measure,
                consumes_multiple_observations=true,
                kind_of_proxy=LearnAPI.Point(),
                observation_scitype=Union{Missing,Finite},
                orientation=$orientation,
                human_name=$name,
                external_aggregation_mode=$mode,
            )

            # friendly show method:
            @fix_show $Measure::$MeasureType

            register($Measure, $(aliases...))

            $MeasureDoc = docstring(
                $Measure_str*"(; levels=nothing, more_options...)",
                scitype=DOC_ORDERED_FACTOR_BINARY,
                body=
                    """

                    \n\nThis is a one-versus-rest version of the binary measure
                    [`$($BinaryMeasure_str)`](@ref), returning a dictionary keyed on target
                    class (level), or a vector (see options below), instead of a single
                    number, even on binary data.

                    $(ConfusionMatrices.DOC_OPTIMISED)

                    `m` can also be called on a confusion matrix.  Construct confusion
                    matrices using [`ConfusionMatrix`](@ref).

                    """,
                footer="$(ConfusionMatrices.DOC_OPTIONS(return_type=true))\n\n"*
                    "$(ConfusionMatrices.DOC_OPTIMISED)\n\n"*
                    "See also [`$($BinaryMeasure)`](@ref), "*
                    "[`$ConfusionMatrices.ConfusionMatrix`](@ref) and "*
                    "[`ConfusionMatrix`](@ref).\n\nCore algorithm: [`Functions.$($f_str)`](@ref)",
            )

            "$($MeasureDoc)"
            $Measure

        end |> eval

        # defined aliases:
        for alias in Symbol.(aliases)
            push!(
                program.args,
                quote
                    "$($MeasureDoc)"
                    const $alias = ($Measure)()
                end,
            )
        end
        eval(program)
    end
end


# -------------------------------------------------------------------
# MulticlassTruePositiveRate, MulticlassTrueNegativeRate,
# MulticlassFalsePositiveRate, MulticlassFalseNegativeRate,
# MulticlassFalseDiscoveryRate, MulticlassPositivePredictiveValue,
# MulticlassNegativePredictiveValue

const macro_avg = Functions.MacroAvg()
const micro_avg = Functions.MicroAvg()
const no_avg    = Functions.NoAvg()

const WARN_MICRO_IGNORING_WEIGHTS =
    "Class weights are unsupported in micro-averaging. Treating weights as uniform. "

for Measure in [
    :MulticlassTruePositiveRate,
    :MulticlassTrueNegativeRate,
    :MulticlassFalsePositiveRate,
    :MulticlassFalseNegativeRate,
    :MulticlassFalseDiscoveryRate,
    :MulticlassPositivePredictiveValue,
    :MulticlassNegativePredictiveValue,
    ]

    let Measure_str = string(Measure),
        BinaryMeasure_str = split(string(Measure), "Multiclass") |> last,
        BinaryMeasure = Symbol(BinaryMeasure_str),
        _Measure = "_$Measure" |> Symbol,
        MeasureType = "$(Measure)Type" |> Symbol,
        MeasureDoc = "$(Measure)Doc" |> Symbol,
        f = snakecase(Measure),
        f_str = string(f),
        orientation = ORIENTATION_GIVEN_MEASURE[BinaryMeasure],
        aliases = map(ALIASES_GIVEN_MEASURE[BinaryMeasure]) do alias
            "multiclass_$alias"
        end,
        mode = MODE_GIVEN_MEASURE[BinaryMeasure],
        name = "multi-class "*NAME_GIVEN_MEASURE[BinaryMeasure],
        program = quote end

        quote
            # type for unrobust measure without argument checks:
            struct $_Measure{
                A<:Functions.MulticlassAvg,
                R<:Union{Vector,LittleDict}, # return type
                L, # level type
                }
                average::A
                return_type::Type{R}
                levels::Union{Nothing,Vector{L}}
                perm::Union{Nothing,Vector{Int}}
                rev::Union{Nothing,Bool}
                checks::Bool
                function $_Measure(
                    average::A,
                    return_type::Type{R},
                    levels::Nothing,
                    perm,
                    rev,
                    checks,
                    ) where {A,R}
                    perm2 = ConfusionMatrices.permutation(perm, rev, levels)
                    rev2 = isnothing(perm2) ? rev : nothing
                    new{A,R,Nothing}(average, return_type, levels, perm2, rev2, checks)
                end
                function $_Measure(
                    average::A,
                    return_type::Type{R},
                    levels::AbstractVector{L},
                    perm,
                    rev,
                    checks,
                    ) where {A,R,L}
                    perm2 = ConfusionMatrices.permutation(perm, rev, levels)
                    rev2 = isnothing(perm2) ? rev : nothing
                    new{A,R,L}(average, return_type, levels, perm2, rev2, checks)
                end
            end

            # ## `_call` acts on confusion matrices and returns a vector in `NoAvg()` case

            # no class weights
            _call(
                measure::$_Measure{A},
                cm::ConfusionMatrices.ConfusionMatrix,
            ) where A = ConfusionMatrices.$f(cm, measure.average)

            # ✓ class weights:
            _call(
                measure::$_Measure{A},
                cm::ConfusionMatrices.ConfusionMatrix,
                class_weights,
            ) where A = ConfusionMatrices.$f(cm, measure.average, vector(class_weights, cm))
            @inline function _call(
                measure::$_Measure{Functions.MicroAvg},
                cm::ConfusionMatrices.ConfusionMatrix,
                class_weights,
                )
                @warn WARN_MICRO_IGNORING_WEIGHTS
                ConfusionMatrices.$f(cm, Functions.MicroAvg())
            end

            # ## `call` on confusion matrices

            # Cases excluding `NoAvg()`:
            (measure::$_Measure)(
                cm::ConfusionMatrices.ConfusionMatrix,
            )  = _call(measure, cm)
            (measure::$_Measure)(
                cm::ConfusionMatrices.ConfusionMatrix,
                class_weights::AbstractDict,
            ) =  _call(measure, cm, class_weights)

            # `NoAvg()` with `Vector` return type:
            (measure::$_Measure{NoAvg,Vector})(
                cm::ConfusionMatrices.ConfusionMatrix,
            ) = _call(measure, cm)
            (measure::$_Measure{NoAvg,Vector})(
                cm::ConfusionMatrices.ConfusionMatrix,
                class_weights::AbstractDict,
            ) =  _call(measure, cm, class_weights)

            # `NoAvg()` with `LittleDict` return type:
            (measure::$_Measure{NoAvg,LittleDict})(
                cm::ConfusionMatrices.ConfusionMatrix,
            ) = dict(_call(measure, cm), cm)
            (measure::$_Measure{NoAvg,LittleDict})(
                cm::ConfusionMatrices.ConfusionMatrix,
                class_weights::AbstractDict,
            ) = dict(_call(measure, cm, class_weights), cm)

            # ## `call` on `(ŷ, y)`

            #  no class weights:
            (measure::$_Measure)(yhat, y) =
                measure(ConfusionMatrices.confmat(
                    yhat,
                    y;
                    levels=measure.levels,
                    perm=measure.perm,
                    rev=measure.rev,
                    checks=measure.checks,
                ))
            (measure::$_Measure)(yhat, y, class_weights::AbstractDict) =
                measure(ConfusionMatrices.confmat(
                    yhat,
                    y;
                    levels=measure.levels,
                    perm=measure.perm,
                    rev=measure.rev,
                    checks=measure.checks,
                ), class_weights)

            # constructor for wrapped measure:

            $Measure(;
                     average=Functions.MacroAvg(),
                     return_type=LittleDict,
                     levels=nothing,
                     perm=nothing,
                     rev=nothing,
                     checks=true,
                     ) = $_Measure(
                         average,
                         return_type,
                         levels,
                         perm,
                         rev,
                         checks,
                     ) |> API.robust_measure |> API.fussy_measure

            # supertype for measures so-constructed:
            $MeasureType = API.FussyMeasure{<:API.RobustMeasure{<:$_Measure}}

            # Allow callable on confusion matrices:
            (measure::$MeasureType)(
                cm::ConfusionMatrices.ConfusionMatrix,
                class_weights...) =
                    API.unwrap(API.unwrap(measure))(cm, class_weights...)

            # these traits will be inherited by `$Measure`:
            @trait(
                $_Measure,
                consumes_multiple_observations=true,
                kind_of_proxy=LearnAPI.Point(),
                observation_scitype=Union{Missing,Finite},
                supports_class_weights=true,
                orientation=$orientation,
                human_name=$name,
                external_aggregation_mode=$mode,
            )

            # friendly show method:
            @fix_show $Measure::$MeasureType

            register($Measure, $(aliases...))

            const $MeasureDoc = docstring(
                $Measure_str*"(; average=macro_avg, levels=nothing, more_options...)",
                scitype=DOC_ORDERED_FACTOR_BINARY,
                body=
                    """

                    \n\nThis is an averaged one-versus-rest version of the binary
                    [`$($BinaryMeasure_str)`](@ref). Or it can return a dictionary keyed
                    on target class (or a vector); see `average` options below.

                    $(ConfusionMatrices.DOC_OPTIMISED)

                    You can also call `m` on confusion matrices. Construct confusion
                    matrices using [`ConfusionMatrix`](@ref).

                    """,
                footer=
                    "$(ConfusionMatrices.DOC_OPTIONS(return_type=true, average=true))\n\n"*
                    "$(ConfusionMatrices.DOC_OPTIMISED)\n\n"*
                    "See also [`$($BinaryMeasure)`](@ref), "*
                    "[`$ConfusionMatrices.ConfusionMatrix`](@ref) and "*
                    "[`ConfusionMatrix`](@ref).\n\nCore algorithm: [`Functions.$($f_str)`](@ref)",
            )

            "$($MeasureDoc)"
            $Measure

        end |> eval

        # defined aliases:
        for alias in Symbol.(aliases)
            push!(
                program.args,
                quote
                    "$($MeasureDoc)"
                    const $alias = ($Measure)()
                end,
            )
        end
        eval(program)

    end
end

# -------------------------------------------------------------------
# MulticlassFScore

# type for unrobust measure without argument checks:
struct _MulticlassFScore{
    A<:Functions.MulticlassAvg,
    R<:Union{Vector,LittleDict}, # return type
    L, # level type
    T, # type of beta
    }
    beta::T
    average::A
    return_type::Type{R}
    levels::Union{Nothing,Vector{L}}
    perm::Union{Nothing,Vector{Int}}
    rev::Union{Nothing,Bool}
    checks::Bool
    function _MulticlassFScore(
        beta::T,
        average::A,
        return_type::Type{R},
        levels::Nothing,
        perm,
        rev,
        checks,
        ) where {A,R,T}
        perm2 = ConfusionMatrices.permutation(perm, rev, levels)
        rev2 = isnothing(perm2) ? rev : nothing
        new{A,R,Nothing,T}(beta, average, return_type, levels, perm2, rev2, checks)
    end
    function _MulticlassFScore(
        beta::T,
        average::A,
        return_type::Type{R},
        levels::AbstractVector{L},
        perm,
        rev,
        checks,
        ) where {A,R,L,T}
        perm2 = ConfusionMatrices.permutation(perm, rev, levels)
        rev2 = isnothing(perm2) ? rev : nothing
        new{A,R,L,T}(beta, average, return_type, levels, perm2, rev2, checks)
    end
end

# ## `_call` acts on confusion matrices and returns a vector in `NoAvg()` case

# no class weights
_call(
    measure::_MulticlassFScore{A},
    cm::ConfusionMatrices.ConfusionMatrix,
) where A = ConfusionMatrices.multiclass_fscore(cm, measure.beta, measure.average)

# ✓ class weights:
_call(
    measure::_MulticlassFScore{A},
    cm::ConfusionMatrices.ConfusionMatrix,
    class_weights,
) where A = ConfusionMatrices.multiclass_fscore(
    cm,
    measure.beta,
    measure.average,
    vector(class_weights, cm),
)
@inline function _call(
    measure::_MulticlassFScore{Functions.MicroAvg},
    cm::ConfusionMatrices.ConfusionMatrix,
    class_weights,
    )
    @warn WARN_MICRO_IGNORING_WEIGHTS
    ConfusionMatrices.multiclass_fscore(cm, measure.beta, Functions.MicroAvg())
end

# ## `call` on confusion matrices

# Cases excluding `NoAvg()`:
(measure::_MulticlassFScore)(
    cm::ConfusionMatrices.ConfusionMatrix,
)  = _call(measure, cm)
(measure::_MulticlassFScore)(
    cm::ConfusionMatrices.ConfusionMatrix,
    class_weights::AbstractDict,
) =  _call(measure, cm, class_weights)

# `NoAvg()` with `Vector` return type:
(measure::_MulticlassFScore{NoAvg,Vector})(
    cm::ConfusionMatrices.ConfusionMatrix,
) = _call(measure, cm)
(measure::_MulticlassFScore{NoAvg,Vector})(
    cm::ConfusionMatrices.ConfusionMatrix,
    class_weights::AbstractDict,
) =  _call(measure, cm, class_weights)

# `NoAvg()` with `LittleDict` return type:
(measure::_MulticlassFScore{NoAvg,LittleDict})(
    cm::ConfusionMatrices.ConfusionMatrix,
) = dict(_call(measure, cm), cm)
(measure::_MulticlassFScore{NoAvg,LittleDict})(
    cm::ConfusionMatrices.ConfusionMatrix,
    class_weights::AbstractDict,
) = dict(_call(measure, cm, class_weights), cm)

# ## `call` on `(ŷ, y)`

#  no class weights:
(measure::_MulticlassFScore)(yhat, y) =
    measure(ConfusionMatrices.confmat(
        yhat,
        y;
        levels=measure.levels,
        perm=measure.perm,
        rev=measure.rev,
        checks=measure.checks,
    ))
(measure::_MulticlassFScore)(yhat, y, class_weights::AbstractDict) =
    measure(ConfusionMatrices.confmat(
        yhat,
        y;
        levels=measure.levels,
        perm=measure.perm,
        rev=measure.rev,
        checks=measure.checks,
    ), class_weights)

# constructor for wrapped measure:

MulticlassFScore(;
                 β=1.0,
                 beta=β,
                 average=Functions.MacroAvg(),
                 return_type=LittleDict,
                 levels=nothing,
                 perm=nothing,
                 rev=nothing,
                 checks=true,
                 ) = _MulticlassFScore(
                     beta,
                     average,
                     return_type,
                     levels,
                     perm,
                     rev,
                     checks,
                 ) |> API.robust_measure |> API.fussy_measure
MulticlassFScore(beta; kwargs...) = Multiclass(; beta, kwargs...)

# supertype for measures so-constructed:
MulticlassFScoreType = API.FussyMeasure{
    <:API.RobustMeasure{<:_MulticlassFScore}
}

# Allow callable on confusion matrices:
(measure::MulticlassFScoreType)(
    cm::ConfusionMatrices.ConfusionMatrix,
    class_weights...) =
        API.unwrap(API.unwrap(measure))(cm, class_weights...)

# these traits will be inherited by `MulticlassFScore`:
@trait(
    _MulticlassFScore,
    consumes_multiple_observations=true,
    kind_of_proxy=LearnAPI.Point(),
    observation_scitype=Union{Missing,Finite},
    supports_class_weights=true,
    orientation=Score(),
    human_name="multi-class ``F_β`` score",
    external_aggregation_mode=Mean(),
)

# friendly show method:
@fix_show MulticlassFScore::MulticlassFScoreType

register(
    MulticlassFScore,
    "macro_f1score",
    "micro_f1score",
    "multiclass_f1score",
)

const MulticlassFScoreDoc = docstring(
    "MulticlassFScore(; average=macro_avg, levels=nothing, more_options...)",
    scitype=DOC_ORDERED_FACTOR_BINARY,
    body=
        """

        \n\nThis is an averaged one-versus-rest version of the binary [`FScore`](@ref). Or
        it can return a dictionary keyed on target class (or a vector); see `average`
        options below. The `levels` and `rev` options have no effect unless
        `average=NoAvg()`.

        $(ConfusionMatrices.DOC_OPTIMISED)

        You can also call `m` on confusion matrices. Construct confusion matrices using
        [`ConfusionMatrix`](@ref).

                        """,
    footer=
        "$(ConfusionMatrices.DOC_OPTIONS(return_type=true, average=true, beta=true))\n\n"*
        "$(ConfusionMatrices.DOC_OPTIMISED)\n\n"*
        "See also [`$(FScore)`](@ref), "*
        "[`$ConfusionMatrices.ConfusionMatrix`](@ref) and "*
        "[`ConfusionMatrix`](@ref).\n\nCore algorithm: "*
        "[`Functions.multiclass_fscore`](@ref)",
)

"$MulticlassFScoreDoc"
MulticlassFScore
const micro_f1score = MulticlassFScore(average=micro_avg)
"$MulticlassFScoreDoc"
const macro_f1score = MulticlassFScore(average=macro_avg)
"$MulticlassFScoreDoc"
const multiclass_f1score = macro_f1score
