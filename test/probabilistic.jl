@testset "AveragePrecision" begin
    y = categorical(["O", "X", "X", "X", "X", "O", "O", "O", "X", "X"], ordered=true)
    scores = [0.3, 0.2, 0.4, 0.9, 0.1, 0.4, 0.5, 0.2, 0.8, 0.7]
    ŷ = UnivariateFinite(["O", "X"], scores, augment=true, pool=y)
    core = Functions.average_precision(scores, y, "X")
    wrapped = @test_logs AveragePrecision()(ŷ, y)
    aliased = average_precision(ŷ, y)
    @test  core == wrapped == aliased

    # unordered case:
    y = categorical(["O", "X", "X", "X", "X", "O", "O", "O", "X", "X"])
    ŷ = UnivariateFinite(["O", "X"], scores, augment=true, pool=y)
    wrapped = @test_logs(
        (:warn, StatisticalMeasures.warning_unordered(levels(y))),
        AveragePrecision()(ŷ, y),
    )
    @test wrapped == core
end

@testset "AreaUnderCurve" begin
    # this is random binary and random scores generated with numpy
    # then using roc_auc_score from sklearn to get the AUC
    # we check that we recover a comparable AUC and that it's invariant
    # to ordering.
    c = ["neg", "pos"]
    y = categorical(c[[0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0,
                     1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1,
                     1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1,
                     1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0,
                     1, 0] .+ 1])
    probs = [
        0.90237535, 0.41276349, 0.94511611, 0.08390761, 0.55847392,
        0.26043136, 0.78565351, 0.20133953, 0.7404382 , 0.15307601,
        0.59596716, 0.8169512 , 0.88200483, 0.23321489, 0.94050483,
        0.27593662, 0.60702176, 0.36427036, 0.35481784, 0.06416543,
        0.45576954, 0.12354048, 0.79830435, 0.15799818, 0.20981099,
        0.43451663, 0.24020098, 0.11401055, 0.25785748, 0.86490263,
        0.75715379, 0.06550534, 0.12628999, 0.18878245, 0.1283757 ,
        0.76542903, 0.8780248 , 0.86891113, 0.24835709, 0.06528076,
        0.72061354, 0.89451634, 0.95634394, 0.07555979, 0.16345437,
        0.43498831, 0.37774708, 0.31608861, 0.41369339, 0.95691113]

    ŷ = UnivariateFinite(y[1:2], probs, augment=true)
    @test isapprox(auc(ŷ, y), 0.455716, rtol=1e-4)
    ŷ_unwrapped = [ŷ...]
    @test isapprox(auc(ŷ_unwrapped, y), 0.455716, rtol=1e-4)

    # reversing the roles of positive and negative should return very
    # similar score
    y2 = deepcopy(y);
    levels!(y2, reverse(levels(y2)));
    @test y == y2
    ŷ2 = UnivariateFinite(y2[1:2], probs, augment=true)
    # check positive class has changed:
    @test levels(y) != levels(y2)
    @test CategoricalArrays.levels(ŷ) !=
        CategoricalArrays.levels(ŷ2)
    # check probability assignments are not changed:
    @test pdf.(ŷ, "pos") == pdf.(ŷ2, "pos")
    # test auc is the same:
    @test isapprox(auc(ŷ2, y2), auc(ŷ, y), rtol=1e-4)
end

@testset "NonMissingCatArrOrSub" begin
    y = categorical(['a', 'b', 'a'])
    @test y isa StatisticalMeasures.NonMissingCatArrOrSub
    @test view(y, 1:2) isa StatisticalMeasures.NonMissingCatArrOrSub
    @test !(unwrap.(y) isa StatisticalMeasures.NonMissingCatArrOrSub)
    y = categorical([missing, 'a', 'b', 'a'])
    @test !(y isa StatisticalMeasures.NonMissingCatArrOrSub)
    @test !(view(y, 1:2) isa StatisticalMeasures.NonMissingCatArrOrSub)
end

@testset "PrecisionAtFixedRecall" begin
    y = categorical(["O", "X", "X", "X", "X", "O", "O", "O", "X", "X"], ordered=true)
    scores = [0.3, 0.2, 0.4, 0.9, 0.1, 0.4, 0.5, 0.2, 0.8, 0.7]
    ŷ = UnivariateFinite(["O", "X"], scores, augment=true, pool=y)
    recall_thresholds = [0.1, 0.2, 0.4, 0.51, 0.74, 0.95]
    for recall_threshold in recall_thresholds
        core = Functions.precision_at_fixed_recall(scores, y, "X"; recall_threshold)
        wrapped = @test_logs PrecisionAtFixedRecall(; recall_threshold)(ŷ, y)
        @test core == wrapped
    end

    # check warning issued in unordered case:
    y = categorical(["O", "X", "X", "X", "X", "O", "O", "O", "X", "X"])
    ŷ = UnivariateFinite(["O", "X"], scores, augment=true, pool=y)
    @test_logs(
        (:warn, StatisticalMeasures.warning_unordered(levels(y))),
        PrecisionAtFixedRecall(0.4)(ŷ, y),
    )
end

@testset "Log, Brier, Spherical - finite case" begin
    y = categorical(collect("abb"))
    L = [y[1], y[2]]
    d1 = UnivariateFinite(L, [0.1, 0.9]) # a
    d2 = UnivariateFinite(L, Float32[0.4, 0.6]) # b
    d3 = UnivariateFinite(L, [0.2, 0.8]) # b
    yhat = [d1, d2, d3]
    ym = vcat(y, [missing,])
    yhatm = vcat(yhat, [d3, ])

    # versions of yhat that is a UnivariateFiniteArray:
    yhat_u = UnivariateFinite(L, [0.1 0.9; 0.4 0.6; 0.2 0.8])
    @test Float32.(pdf.(yhat, 'a')) ≈ pdf.(yhat_u, 'a')

    @test log_loss(yhat, y) ≈
        Float32(-(log(0.1) + log(0.6) + log(0.8))/3)  ≈ log_loss(yhat_u, y)
    @test log_loss(yhatm, ym) ≈
        Float32(-(log(0.1) + log(0.6) + log(0.8))/4)
    w = rand(srng(123), 3)
    @test Float32(log_loss(yhat, y, w)) ≈
        -Float32((w[1]*log(0.1) + w[2]*log(0.6) + w[3]*log(0.8))/length(w)) ≈
        Float32(log_loss(yhat_u, y, w))
    w_class = Dict('a' => 4.3, 'b' => 2.9)
    @test Float32(log_loss(yhat, y, w_class)) ≈
        -Float32((4.3*log(0.1) + 2.9*log(0.6) + 2.9*log(0.8))/3) ≈
        Float32(log_loss(yhat_u, y, w_class))
    @test Float32(log_score(yhat, y)) ≈ -Float32(log_loss(yhat, y)) ≈
        -Float32(log_loss(yhat_u, y))
    @test log_score(yhat, y, w, w_class) ≈ - log_loss(yhat, y, w, w_class)
    @test measurements(log_loss, yhat_u, y) ≈ [-log(0.1), -log(0.6), -log(0.8)]
    @test measurements(log_loss, yhat_u, y, w) ≈
        w .* [-log(0.1), -log(0.6), -log(0.8)]
    @test measurements(log_loss, yhat_u, y, w_class) ≈
        [-4.3*log(0.1), -2.9*log(0.6), -2.9*log(0.8)]

    yhat = yhat_u

    # sklearn test
    # >>> from sklearn.metrics import log_loss
    # >>> log_loss(["spam", "ham", "ham", "spam","ham","ham"],
    #    [[.1, .9], [.9, .1], [.8, .2], [.35, .65], [0.2, 0.8], [0.3,0.7]])
    # 0.6130097025803921
    y2 = categorical(["spam", "ham", "ham", "spam", "ham", "ham"])
    L2 = CategoricalArrays.levels(y2[1])
    probs = vcat([.1 .9], [.9 .1], [.8 .2], [.35 .65], [0.2 0.8], [0.3 0.7])
    yhat2 = UnivariateFinite(L2, probs)
    y2m = vcat(y2, [missing,])
    yhat2m = UnivariateFinite(L2, vcat(probs, [0.1 0.9]))
    @test log_loss(yhat2, y2) ≈ 0.6130097025803921

    ## Brier
    scores = measurements(BrierScore(), yhat, y)
    @test Float32.(scores) ≈ [-1.62, -0.32, -0.08]
    score = BrierScore()(yhatm, ym)
    @test isapprox(score, sum([-1.62, -0.32, -0.08])/4, atol=1e-6)
    @test BrierLoss()(yhat, y) == -BrierScore()(yhat, y)
    # sklearn test
    # >>> from sklearn.metrics import brier_score_loss
    # >>> brier_score_loss([1, 0, 0, 1, 0, 0], [.9, .1, .2, .65, 0.8, 0.7])
    # 0.21875 NOTE: opposite orientation
    @test -BrierScore()(yhat2, y2) / 2 ≈ 0.21875
    probs2 = [[.1, .9], [Float32(0.9), Float32(1) - Float32(0.9)], [.8, .2],
              [.35, .65], [0.2, 0.8], [0.3, 0.7]]
    yhat3 = [UnivariateFinite(L2, prob) for prob in probs2]
    @test -BrierScore()(yhat3, y2) / 2 ≈ 0.21875
    @test BrierLoss()(yhat3, y2) / 2 ≈ -mean(BrierScore()(yhat3, y2) / 2)

    # Spherical
    s = SphericalScore() # SphericalScore(2)
    norms = [norm(probs[i,:]) for i in 1:size(probs, 1)]
    scores =  (pdf.(yhat2, y2) ./ norms)
    @test scores ≈  measurements(s, yhat2, y2)
    @test mean(scores) ≈ s(yhat2, y2)
    w = rand(srng(13), length(y2))
    @test w .* scores ≈ measurements(s, yhat2, y2, w)
    # non-performant version:
    yhat4 = [yhat2...]
    @test mean(scores) ≈  s(yhat4, y2)
end

@testset "LogScore, BrierScore, SphericalScore - infinite case" begin
    uniform = Distributions.Uniform(2, 5)
    betaprime = Distributions.BetaPrime()
    discrete_uniform = Distributions.DiscreteUniform(2, 5)
    w = [2, 3]

    # brier
    yhat = [uniform, uniform]
    @test isapprox(measurements(brier_score, yhat, [1.0, 1.0]) |> last, -1/3)
    @test isapprox(measurements(brier_score, yhat, [missing, 4.0]) |> last,  1/3)
    @test isapprox(measurements(brier_score, yhat, [1.0, 1.0], w) |> last, -1)
    yhat = [discrete_uniform, discrete_uniform]
    @test isapprox(
        measurements(brier_score, yhat, [missing, 1.0]) |> last,
        -1/4,
        )
    @test isapprox(brier_score(yhat, [4.0, 4.0]), 1/4)

    # spherical
    yhat = [uniform, uniform]
    @test isapprox(measurements(spherical_score, yhat, [1.0, 1.0]), [0, 0])
    @test isapprox(
        measurements(spherical_score, yhat, [NaN, 4.0]),
        [0, 1/sqrt(3),],
    )
    @test isapprox(
        measurements(spherical_score, yhat, [4.0, 4.0], w),
        [2/sqrt(3), sqrt(3),],
    )
    yhat = [discrete_uniform, discrete_uniform]
    @test isapprox(measurements(spherical_score, yhat, [NaN, 1.0]), [0, 0])
    @test isapprox(measurements(spherical_score, yhat, [4.0, 4.0]), [1/2, 1/2])

    # log
    yhat = [uniform, uniform]
    @test log_score(yhat, [4.0, 4.0]) ≈ mean([-log(3), -log(3)])
    @test log_score(yhat, [4.0, 4.0], w) ≈ sum([-2*log(27)/3, -log(27)])/2
    yhat = [discrete_uniform, discrete_uniform]
    # issue https://github.com/JuliaStats/Distributions.jl/issues/1392
    @test_broken  isapprox(log_score(yhat, [missing, 4.0]), [-log(4),])

    # errors
    @test_throws(StatisticalMeasures.ERR_L2_NORM,
                 brier_score([betaprime, betaprime], [1.0, 1.0]))
    s = SphericalScore(alpha=1)
    @test_throws StatisticalMeasures.ERR_UNSUPPORTED_ALPHA s(yhat, [1.0, 1.0])
end

@testset "ContinuousBoyceIndex" begin
    rng = srng(1234)
    # Simple synthetic test: perfectly separates positives and negatives
    c = ["neg", "pos"]
    probs = repeat(0.0:0.1:0.9, inner = 10) .+ rand(rng, 100) .* 0.1
    y = categorical(probs .> rand(rng, 100), ordered=true)
    ŷ = UnivariateFinite(levels(y), probs, augment=true)
    # Should be pretty high
    @test cbi(ŷ, y) ≈ 0.87 atol=0.01

    # Passing different correlation methods works
    @test ContinuousBoyceIndex(cor=cor)(ŷ, y) ≈ 0.90 atol = 0.01
    @test ContinuousBoyceIndex(nbins = 11, binwidth = 0.03)(ŷ, y) ≈ 0.77 atol = 0.01

    # Randomized test: shuffled labels, should be near 0
    y_shuf = copy(y)
    MLUtils.shuffle!(rng, y_shuf)
    @test (cbi(ŷ, y_shuf)) ≈ 0.0 atol=0.1

    # Test invariance to order
    idx = randperm(length(y))
    @test isapprox(cbi(ŷ[idx], y[idx]), cbi(ŷ, y), atol=1e-8)

    # Test with all positives or all negatives return NaN
    y_allpos = categorical(trues(100), levels = levels(y), ordered=true)
    y_allneg = categorical(falses(100), levels = levels(y), ordered=true)
    @test isnan(cbi(ŷ, y_allpos))
    @test isnan(cbi(ŷ, y_allneg))

    yunordered = categorical(y, ordered=false)
    unordered_warning = StatisticalMeasures.warning_unordered([false, true])
    @test_logs(
        (:warn, unordered_warning),
        cbi(ŷ, yunordered),
     )

    cbi_dropped_bins = @test_logs(
        (:info, "removing 91 bins without any observations"),
        ContinuousBoyceIndex(; verbosity = 2, min =0.0, max = 2.0, nbins = 191)(ŷ, y),
    )
    # These two are identical because bins are dropped
    @test cbi_dropped_bins ==
        ContinuousBoyceIndex(; min = 0.0, max = 1.2, nbins = 111)(ŷ, y)

    # cbi is silent for verbosity 0
    @test_logs ContinuousBoyceIndex(; verbosity = 0)(ŷ, yunordered)
end

@testset "l2_check" begin
    d = Distributions.Normal()
    yhat = Union{Distributions.Sampleable,Missing}[d, d, missing]
    y = ones(3)
    @test isnothing(StatisticalMeasures.l2_check("dummy", yhat, y))
    # empty vector:
    @test isnothing(StatisticalMeasures.l2_check("dummy", yhat[1:0], Float64[]))
end

@testset "ContinuousRankedProbabilityScore" begin
    @test crps === continuous_ranked_probability_score ===
        ContinuousRankedProbabilityScore()

    # Normal distribution
    @test crps([Distributions.Normal(3.0, 0.0)], [3.0]) == 0.0
    @test crps([Distributions.Normal(3.0, 0.0)], [5.0]) == 2.0
    @test crps([Distributions.Normal(0.0, 1.0)], [0.0]) ≈ (sqrt(2) - 1) / sqrt(π)
    # Reference value computed from closed-form Normal CRPS:
    # σ * (z * (2Φ(z) - 1) + 2ϕ(z) - 1/√π) for μ = 1.5, σ = 2.0, y = 2.3 (z = 0.4)
    @test crps([Distributions.Normal(1.5, 2.0)], [2.3]) ≈ 0.5933761806942994 atol=1e-10

    # Uniform distribution
    @test crps([Distributions.Uniform(0.0, 2.0)], [-1.0]) ≈ 1.0 + 2.0 / 3
    @test crps([Distributions.Uniform(0.0, 2.0)], [3.0]) ≈ 1.0 + 2.0 / 3
    @test crps([Distributions.Uniform(0.0, 2.0)], [1.0]) ≈ 2.0 / 12
    @test crps([Distributions.Uniform(1.0, 4.0)], [2.0]) ≈ 3.0 * (1 / 3 - (1 / 3) * (2 / 3))

    # Exponential distribution
    @test crps([Distributions.Exponential(2.0)], [-1.0]) ≈ 1.0 + 1.0
    @test crps([Distributions.Exponential(2.0)], [0.0]) ≈ 1.0
    @test crps([Distributions.Exponential(2.0)], [3.0]) ≈
        3.0 + 4.0 * exp(-1.5) - 3.0

    # Laplace distribution
    @test crps([Distributions.Laplace(1.0, 2.0)], [1.0]) ≈ 0.5
    @test crps([Distributions.Laplace(1.0, 2.0)], [3.0]) ≈
        2.0 + 2.0 * (exp(-1.0) - 0.75)

    # Logistic distribution
    @test crps([Distributions.Logistic(1.0, 2.0)], [1.0]) ≈ 2.0 * (log(4.0) - 1.0)
    let d_log = Distributions.Logistic(1.0, 2.0), y_log = 2.5
        rng_log = srng(123)
        draws_log = rand(rng_log, d_log, 20_000)
        @test crps([d_log], [y_log]) ≈ crps([draws_log], [y_log]) atol=0.03
    end

    # DiscreteNonParametric
    d_point = Distributions.DiscreteNonParametric([3.0], [1.0])
    @test crps([d_point], [3.0]) == 0.0
    @test crps([d_point], [1.0]) == 2.0

    d_two = Distributions.DiscreteNonParametric([1.0, 3.0], [0.4, 0.6])
    @test crps([d_two], [2.0]) ≈ 0.52

    # Compare O(K) implementation against naive O(K^2) formula
    xs = [-2.5, -0.3, 0.0, 1.7, 4.2]
    ps = [0.1, 0.25, 0.15, 0.3, 0.2]
    d_multi = Distributions.DiscreteNonParametric(xs, ps)
    y_val = 0.8
    naive_crps = sum(ps[i] * abs(xs[i] - y_val) for i in eachindex(xs)) -
        0.5 * sum(ps[i] * ps[j] * abs(xs[i] - xs[j]) for i in eachindex(xs), j in eachindex(xs))
    @test crps([d_multi], [y_val]) ≈ naive_crps

    # Monte Carlo draws (AbstractVector{<:Real})
    draws = [3.0, 1.0, 2.0, 1.0]
    d_emp = Distributions.DiscreteNonParametric([1.0, 2.0, 3.0], [0.5, 0.25, 0.25])
    @test crps([draws], [2.2]) ≈ crps([d_emp], [2.2])

    rng = srng(42)
    mc_draws = rand(rng, Distributions.Normal(1.5, 2.0), 10_000)
    @test crps([mc_draws], [2.3]) ≈ crps([Distributions.Normal(1.5, 2.0)], [2.3]) atol=0.03
    @test_throws StatisticalMeasures.ERR_CRPS_EMPTY_DRAWS crps([Float64[]], [1.0])

    # Unsupported distribution
    b = Distributions.Beta(2, 2)
    @test_throws StatisticalMeasures.err_crps_unsupported(b) crps([b], [0.5])

    # Multiple observations, measurements, weights, and missing values
    yhat = [Distributions.Normal(0.0, 1.0), d_two, missing]
    y = [0.0, 2.0, 1.0]
    w = [1.0, 3.0, 2.0]
    c1 = (sqrt(2) - 1) / sqrt(π)
    c2 = 0.52
    @test measurements(crps, yhat[1:2], y[1:2]) ≈ [c1, c2]
    @test crps(yhat, y) ≈ (c1 + c2) / 3
    @test crps(yhat, y, w) ≈ (1.0 * c1 + 3.0 * c2) / 3

    # Traits
    m = ContinuousRankedProbabilityScore()
    @test API.consumes_multiple_observations(m)
    @test API.kind_of_proxy(m) == StatisticalMeasures.LearnAPI.Distribution()
    @test API.observation_scitype(m) == Union{Missing,ST.Infinite}
    @test API.supports_weights(m)
    @test !API.supports_class_weights(m)
    @test API.orientation(m) == API.Loss()
end

true
