defmodule NxSignal.Filters do
  @moduledoc """
  Common filter functions.
  """
  import Nx.Defn
  import NxSignal.Convolution

  @doc ~S"""
  Performs a median filter on a tensor.

  ## Options

    * `:kernel_shape` - the shape of the sliding window.
    It must be compatible with the shape of the tensor.
  """
  @doc type: :filters
  defn median(t, opts) do
    validate_median_opts!(t, opts)

    idx =
      t
      |> idx_tensor()
      |> Nx.vectorize(:elements)

    t
    |> Nx.slice(start_indices(t, idx), kernel_lengths(opts[:kernel_shape]))
    |> Nx.median()
    |> Nx.devectorize(keep_names: false)
    |> Nx.reshape(t.shape)
    |> Nx.as_type({:f, 32})
  end

  deftransformp validate_median_opts!(t, opts) do
    Keyword.validate!(opts, [:kernel_shape])

    if Nx.rank(t) != Nx.rank(opts[:kernel_shape]) do
      raise ArgumentError, message: "kernel shape must be of the same rank as the tensor"
    end
  end

  deftransformp idx_tensor(t) do
    t
    |> Nx.axes()
    |> Enum.map(&Nx.iota(t.shape, axis: &1))
    |> Nx.stack(axis: -1)
    |> Nx.reshape({:auto, length(Nx.axes(t))})
  end

  deftransformp start_indices(t, idx_tensor) do
    t
    |> Nx.axes()
    |> Enum.map(&idx_tensor[&1])
  end

  deftransformp kernel_lengths(kernel_shape), do: Tuple.to_list(kernel_shape)

  @doc """
  Applies a Wiener filter to the given Nx tensor.

  ## Options

      * `:kernel_size` - filter size given either a number or a tuple. 
        If a number is given, a kernel with the given size, and same number of axes 
        as the input tensor will be used. Defaults to `3`.
      * `:noise` - noise power, given as a scalar. This will be estimated based on the input tensor if `nil`. Defaults to `nil`.

  ## Examples

      iex> t = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
      iex> NxSignal.Filters.wiener(t, kernel_size: {2, 2}, noise: 10)
      #Nx.Tensor<
        f32[3][3]
        [
          [0.25, 0.75, 1.25],
          [1.25, 3.0, 4.0],
          [2.75, 6.0, 7.0]
        ]
      >
  """
  @doc type: :filters
  deftransform wiener(t, opts \\ []) do
    # Validate and extract options
    opts = Keyword.validate!(opts, noise: nil, kernel_size: 3)

    rank = Nx.rank(t)
    kernel_size = Keyword.fetch!(opts, :kernel_size)
    noise = Keyword.fetch!(opts, :noise)

    # Ensure `kernel_size` is a tuple
    kernel_size =
      cond do
        is_integer(kernel_size) -> Tuple.duplicate(kernel_size, rank)
        is_tuple(kernel_size) -> kernel_size
        true -> raise ArgumentError, "kernel_size must be an integer or tuple"
      end

    # Convert `nil` noise to `0.0` so it's always a valid tensor
    noise_t = if is_nil(noise), do: Nx.tensor(0.0), else: Nx.tensor(noise)

    # Compute filter window size
    size = Tuple.to_list(kernel_size) |> Enum.reduce(1, &*/2)

    # Ensure the kernel is the same size as the filter window
    kernel = Nx.broadcast(1.0, kernel_size)

    t
    |> Nx.as_type(:f64)
    |> wiener_n(kernel, noise_t, calculate_noise: is_nil(noise), size: size)
    |> Nx.as_type(Nx.type(t))
  end

  @doc """
  FIR filter design using the window method.

  Computes the coefficients of a finite impulse response (FIR) filter.
  The filter has linear phase (Type I for odd `num_taps`, Type II for even).
  Type II filters have a zero at Nyquist, so a filter requiring gain there
  must use an odd number of taps.

  ## Arguments

    * `num_taps` - number of filter coefficients (filter order + 1).
    * `cutoff` - list of cutoff frequencies in the same units as `sampling_rate`.

  ## Options

    * `:window` - window function to apply. One of `:hamming`, `:hann`,
      `:blackman`, `:bartlett`, `:rectangular`, or `{:kaiser, beta}`.
      Defaults to `:hamming`.
    * `:pass_zero` - if `true`, the DC gain is 1 (lowpass or bandstop);
      if `false`, the DC gain is 0 (highpass or bandpass). Defaults to `true`.
    * `:scale` - if `true`, normalise the coefficients so the frequency
      response is exactly 1 at a reference frequency. Defaults to `true`.
    * `:sampling_rate` - the sampling rate in Hz; `cutoff` is given in the
      same units. Defaults to `2.0` so cutoffs are already normalised to
      `[0, 1]` where `1` equals Nyquist.
    * `:type` - output tensor type. Defaults to `{:f, 32}`.

  ## Examples

      iex> coeffs = NxSignal.Filters.firwin(5, [0.3], window: :hamming, sampling_rate: 2.0)
      iex> Nx.shape(coeffs)
      {5}

  """
  @doc type: :filters
  deftransform firwin(num_taps, cutoff, opts \\ []) do
    opts =
      Keyword.validate!(opts,
        window: :hamming,
        pass_zero: true,
        scale: true,
        sampling_rate: 2.0,
        type: {:f, 32}
      )

    type = opts[:type]
    nyq = opts[:sampling_rate] / 2.0

    if not is_list(cutoff) do
      raise ArgumentError, "cutoff must be a list of frequencies, got: #{inspect(cutoff)}"
    end

    cutoff_list = cutoff |> Enum.map(&(&1 / nyq)) |> Enum.sort()

    # Validate cutoffs are strictly in (0, 1) — after sorting, only the extremes need checking
    first_cutoff = List.first(cutoff_list)
    last_cutoff = List.last(cutoff_list)

    if first_cutoff <= 0.0 do
      raise ArgumentError,
            "cutoff must be strictly between 0 and Nyquist (exclusive), got: #{first_cutoff * nyq}"
    end

    if last_cutoff >= 1.0 do
      raise ArgumentError,
            "cutoff must be strictly between 0 and Nyquist (exclusive), got: #{last_cutoff * nyq}"
    end

    # Type II filters (even num_taps) have a zero at Nyquist.
    # Any filter requiring gain there must use an odd number of taps.
    n_cuts = length(cutoff_list)
    even_n_cuts = rem(n_cuts, 2) == 0

    nyquist_gain =
      (opts[:pass_zero] and even_n_cuts) or
        (not opts[:pass_zero] and not even_n_cuts)

    if nyquist_gain and rem(num_taps, 2) == 0 do
      raise ArgumentError,
            "a filter with non-zero gain at Nyquist (e.g. highpass) requires " <>
              "an odd number of taps, got: #{num_taps}"
    end

    m = (num_taps - 1) / 2.0
    alpha = Nx.subtract(Nx.iota({num_taps}, type: type), m)

    # Build ideal impulse response by summing contributions from each passband.
    # Passband pairs are selected at compile time from [0, c1, c2, ..., cn, 1].
    all_freqs = [0.0 | cutoff_list] ++ [1.0]

    h =
      all_freqs
      |> Enum.chunk_every(2, 1, :discard)
      |> Enum.with_index()
      |> Enum.filter(fn {_pair, i} ->
        if opts[:pass_zero], do: rem(i, 2) == 0, else: rem(i, 2) == 1
      end)
      |> Enum.reduce(Nx.broadcast(Nx.tensor(0.0, type: type), {num_taps}), fn {[a, b], _i}, acc ->
        firwin_contribution(a, b, alpha, acc)
      end)

    w = firwin_build_window(num_taps, opts[:window], type)
    h = Nx.multiply(h, w)

    if opts[:scale] do
      firwin_scale(h, alpha, cutoff_list, opts[:pass_zero])
    else
      h
    end
  end

  defnp firwin_contribution(a, b, alpha, acc) do
    contribution_a = a * NxSignal.Waveforms.sinc(a * alpha)
    contribution_b = b * NxSignal.Waveforms.sinc(b * alpha)
    acc + contribution_b - contribution_a
  end

  deftransformp firwin_scale(h, alpha, cutoff_list, pass_zero) do
    scale_freq =
      cond do
        pass_zero ->
          0.0

        match?([_], cutoff_list) ->
          1.0

        true ->
          [first, second | _] = cutoff_list
          (first + second) / 2.0
      end

    scale_factor =
      Nx.abs(
        Nx.dot(
          h,
          Nx.cos(Nx.multiply(alpha, :math.pi() * scale_freq))
        )
      )

    Nx.divide(h, scale_factor)
  end

  deftransformp firwin_build_window(num_taps, window, type) do
    case window do
      :hamming ->
        NxSignal.Windows.hamming(num_taps, is_periodic: false, type: type)

      :hann ->
        NxSignal.Windows.hann(num_taps, is_periodic: false, type: type)

      :blackman ->
        NxSignal.Windows.blackman(num_taps, is_periodic: false, type: type)

      :bartlett ->
        NxSignal.Windows.bartlett(num_taps, type: type)

      :rectangular ->
        NxSignal.Windows.rectangular(num_taps, type: type)

      {:kaiser, beta} ->
        NxSignal.Windows.kaiser(num_taps, beta: beta, is_periodic: false, type: type)

      _ ->
        raise ArgumentError,
              "unknown window #{inspect(window)}, supported: " <>
                ":hamming, :hann, :blackman, :bartlett, :rectangular, {:kaiser, beta}"
    end
  end

  defnp wiener_n(t, kernel, noise, opts) do
    size = opts[:size]

    # Compute local mean using "same" mode in correlation
    l_mean = correlate(t, kernel, mode: :same) / size

    # Compute local variance
    l_var =
      correlate(t ** 2, kernel, mode: :same)
      |> Nx.divide(size)
      |> Nx.subtract(l_mean ** 2)

    # Ensure `noise` is a tensor to avoid `nil` issues in `defnp`
    noise =
      case opts[:calculate_noise] do
        true -> Nx.mean(l_var)
        false -> noise
      end

    # Apply Wiener filter formula
    res = (t - l_mean) * (1 - noise / l_var)
    Nx.select(l_var < noise, l_mean, res + l_mean)
  end

  @doc ~S"""
  Filters `x` with a cascade of second-order sections (biquads).

  `sos` has shape `{l, 6}`, each row `[b0, b1, b2, a0, a1, a2]`, as
  returned by `NxSignal.LTI.zpk2sos/4`. Each section is normalised by its
  `a0`. Second-order sections are the numerically robust way to apply an
  IIR filter of any order; prefer them to `lfilter/4` above order 4 or so,
  especially in `f32`.

  Each section runs in direct form II transposed, as scipy's `sosfilt`.

  ## Options

    * `:axis` - the axis to filter along. The other axes are treated as
      batch dimensions. Defaults to `-1`.

    * `:initial_state` - the initial state of each section, with shape
      `{l, ...}` where `...` is the shape of `x` with the filter axis
      replaced by `2`. When given, the result is `{y, final_state}`, so a
      long signal can be filtered in blocks by passing each block's final
      state to the next.

    * `:method` - `:scan` (the default) computes the recursion with a
      parallel prefix scan over the signal, in `O(log n)` depth.
      `:sequential` runs it one sample at a time in a `while` loop, as
      scipy does. See "Precision" below.

  The output type is the floating merge of the types of `x`, `sos` and the
  initial state. `sos` may be vectorized: with the same vectorized axes as
  `x`, each signal gets its own filter.

  An unstable filter (a pole outside the unit circle) is not detected: its
  output diverges and becomes non-finite, as in scipy.

  ## Precision

  The scan multiplies each section's state matrix by itself over long
  spans of the signal, where a loop only applies it once per sample. In `f64` the
  two agree closely. In `f32`, when the poles are close to $z = 1$ (a low
  cutoff relative to the sample rate), the scan's error is a few times a
  loop's: over a second of noise at 44.1 kHz, about 2× for a 220 Hz
  Butterworth low-pass and 6× at 44 Hz. Use `f64`, or `method: :sequential`,
  for very low cutoffs.

  ## Examples

      iex> sos = Nx.tensor([[1.0, 0.0, 0.0, 1.0, -0.5, 0.0]])
      iex> NxSignal.Filters.sosfilt(sos, Nx.tensor([1.0, 0.0, 0.0, 0.0]))
      #Nx.Tensor<
        f32[4]
        [1.0, 0.5, 0.25, 0.125]
      >

  Filtering in two blocks gives the same output as filtering in one:

      iex> sos = Nx.tensor([[1.0, 0.0, 0.0, 1.0, -0.5, 0.0]])
      iex> {y, state} = NxSignal.Filters.sosfilt(sos, Nx.tensor([1.0, 0.0]), initial_state: Nx.tensor([[0.0, 0.0]]))
      iex> y
      #Nx.Tensor<
        f32[2]
        [1.0, 0.5]
      >
      iex> {y, _state} = NxSignal.Filters.sosfilt(sos, Nx.tensor([0.0, 0.0]), initial_state: state)
      iex> y
      #Nx.Tensor<
        f32[2]
        [0.25, 0.125]
      >
  """
  @doc type: :filters
  deftransform sosfilt(sos, x, opts \\ []) do
    opts = Keyword.validate!(opts, [:initial_state, axis: -1, method: :scan])
    method = validate_method!(opts[:method])

    num_sections =
      case Nx.shape(sos) do
        {num_sections, 6} ->
          num_sections

        shape ->
          raise ArgumentError, "sos must have shape {sections, 6}, got: #{inspect(shape)}"
      end

    type = filter_type([sos, x, opts[:initial_state]])
    axis = Nx.axis_index(x, opts[:axis])
    state = initial_state(opts[:initial_state], [num_sections], x, axis, 2, type)

    {y, final_state} =
      filter_along_axis(Nx.as_type(x, type), axis, state, [Nx.as_type(sos, type)], 1, fn
        [sos], x, state -> sosfilt_n(sos, x, state, method: method)
      end)

    if opts[:initial_state], do: {y, final_state}, else: y
  end

  defnp sosfilt_n(sos, x, state, opts) do
    num_sections = Nx.axis_size(sos, 0)

    {_, y, final_state, _} =
      while {i = 0, y = x, final_state = state, sos}, i < num_sections do
        section = sos[i]
        a0 = section[3]

        {y, section_state} =
          NxSignal.Internal.df2t_filter(
            section[0..2] / a0,
            section[3..5] / a0,
            y,
            final_state[i],
            method: opts[:method]
          )

        {i + 1, y, Nx.put_slice(final_state, [i, 0], Nx.new_axis(section_state, 0)), sos}
      end

    {y, final_state}
  end

  @doc ~S"""
  Filters `x` with the transfer function `b / a`.

  Computes
  $$y[n] = \frac{1}{a_0} \left( \sum_{k=0}^{M} b_k x[n-k] - \sum_{k=1}^{N} a_k y[n-k] \right)$$
  in direct form II transposed, as scipy's `lfilter`. `b` and `a`
  are 1-D tensors in increasing powers of $z^{-1}$; a shorter one is padded
  with zeros on the right. `a[0]` must be non-zero.

  A high-order filter given as one `(b, a)` pair is numerically fragile;
  use `sosfilt/3` above order 4 or so. For an FIR filter (`a = [1]`),
  `NxSignal.Convolution.convolve/3` is faster.

  ## Options

    * `:axis` - the axis to filter along. The other axes are treated as
      batch dimensions. Defaults to `-1`.

    * `:initial_state` - the initial state, with the shape of `x` with the
      filter axis replaced by `max(Nx.size(a), Nx.size(b)) - 1`. When given,
      the result is `{y, final_state}`. See `lfilter_zi/2` for the state
      that avoids a start-up transient.

    * `:method` - `:sequential` (the default) runs the recursion one
      sample at a time in a `while` loop, as scipy does. `:scan` computes it
      with a parallel prefix scan over the signal, in `O(log n)` depth, and
      is only reliable up to order 2: it forms powers of the filter's
      companion matrix, which for higher orders lose all accuracy, even in
      `f64` and for stable filters. Use `sosfilt/3` to scan a high-order
      filter.

  The output type is the floating merge of the types of `x`, `b`, `a` and
  the initial state.

  ## Examples

  An integrator is a running sum:

      iex> NxSignal.Filters.lfilter(Nx.tensor([1.0]), Nx.tensor([1.0, -1.0]), Nx.tensor([1, 2, 3, 4]))
      #Nx.Tensor<
        f32[4]
        [1.0, 3.0, 6.0, 10.0]
      >

  Starting from `lfilter_zi/2`, scaled by the first sample, a constant
  input gives a constant output:

      iex> b = Nx.tensor([0.5])
      iex> a = Nx.tensor([1.0, -0.5])
      iex> zi = NxSignal.Filters.lfilter_zi(b, a)
      iex> {y, _state} = NxSignal.Filters.lfilter(b, a, Nx.tensor([2.0, 2.0, 2.0]), initial_state: Nx.multiply(zi, 2.0))
      iex> y
      #Nx.Tensor<
        f32[3]
        [2.0, 2.0, 2.0]
      >
  """
  @doc type: :filters
  deftransform lfilter(b, a, x, opts \\ []) do
    opts = Keyword.validate!(opts, [:initial_state, axis: -1, method: :sequential])
    method = validate_method!(opts[:method])

    for {name, coeffs} <- [b: b, a: a], Nx.rank(coeffs) != 1 do
      raise ArgumentError,
            "#{name} must be a 1-D tensor, got shape: #{inspect(Nx.shape(coeffs))}"
    end

    type = filter_type([b, a, x, opts[:initial_state]])
    {b, a} = NxSignal.Internal.normalize_tf(Nx.as_type(b, type), Nx.as_type(a, type))
    state_size = Nx.axis_size(a, 0) - 1
    axis = Nx.axis_index(x, opts[:axis])
    x = Nx.as_type(x, type)

    cond do
      state_size > 0 ->
        state = initial_state(opts[:initial_state], [], x, axis, state_size, type)

        {y, final_state} =
          filter_along_axis(x, axis, state, [b, a], 0, fn
            [b, a], x, state -> NxSignal.Internal.df2t_filter(b, a, x, state, method: method)
          end)

        if opts[:initial_state], do: {y, final_state}, else: y

      opts[:initial_state] ->
        raise ArgumentError,
              "a pure gain (b and a with one coefficient each) has no state, so :initial_state is not supported"

      true ->
        Nx.multiply(b[0], x)
    end
  end

  @doc ~S"""
  Computes the initial state of `lfilter/4` for the steady state of a step
  response.

  With this state, a unit step input gives a constant output from the
  first sample, with no start-up transient. Scale it by the first sample of
  the signal before passing it as `:initial_state`. It solves
  $(I - A)\, z_i = B$, where $(A, B)$ is the filter's state-space form in
  direct form II transposed, as scipy's `lfilter_zi`.

  A filter with a pole at $z = 1$ has no steady state, and the result is
  not finite.

  ## Examples

      iex> NxSignal.Filters.lfilter_zi(Nx.tensor([0.5]), Nx.tensor([1.0, -0.5]))
      #Nx.Tensor<
        f32[1]
        [0.5]
      >
  """
  @doc type: :filters
  defn lfilter_zi(b, a) do
    {b, a} = lfilter_zi_normalize(b, a)
    {transition, input_gain} = NxSignal.Internal.df2t_state_space(b, a)
    state_size = Nx.axis_size(input_gain, 0)
    Nx.LinAlg.solve(Nx.eye(state_size, type: Nx.type(transition)) - transition, input_gain)
  end

  deftransformp lfilter_zi_normalize(b, a) do
    if max(Nx.axis_size(b, 0), Nx.axis_size(a, 0)) == 1 do
      raise ArgumentError, "a pure gain (b and a with one coefficient each) has no state"
    end

    type = filter_type([b, a])
    NxSignal.Internal.normalize_tf(Nx.as_type(b, type), Nx.as_type(a, type))
  end

  defp validate_method!(method) when method in [:scan, :sequential], do: method

  defp validate_method!(method) do
    raise ArgumentError, "expected :method to be :scan or :sequential, got: #{inspect(method)}"
  end

  defp filter_type(tensors) do
    tensors
    |> Enum.reject(&is_nil/1)
    |> Enum.map(&Nx.type/1)
    |> Enum.reduce(&Nx.Type.merge/2)
    |> Nx.Type.to_floating()
  end

  defp initial_state(state, leading, x, axis, state_size, type) do
    expected = List.to_tuple(leading ++ Tuple.to_list(put_elem(Nx.shape(x), axis, state_size)))

    case state do
      nil ->
        Nx.broadcast(Nx.tensor(0, type: type), expected)

      state ->
        if Nx.shape(state) != expected do
          raise ArgumentError,
                ":initial_state must have shape #{inspect(expected)}, got: #{inspect(Nx.shape(state))}"
        end

        Nx.as_type(state, type)
    end
  end

  # Every tensor given to `fun` carries the same vectorized axes,
  # [condensed_vectors, batch], so their order is known when restoring.
  defp filter_along_axis(x, axis, state, coeffs, num_leading, fun) do
    rank = Nx.rank(x)
    n = Nx.axis_size(x, axis)
    batch_axes = Enum.reject(0..(rank - 1), &(&1 == axis))
    perm = batch_axes ++ [axis]

    state_perm =
      Enum.map(batch_axes, &(&1 + num_leading)) ++
        Enum.to_list(0..(num_leading - 1)//1) ++ [axis + num_leading]

    batch_shape = Enum.map(batch_axes, &Nx.axis_size(x, &1))

    [x_t, state_t | coeffs] =
      Nx.broadcast_vectors([
        Nx.transpose(x, axes: perm),
        Nx.transpose(state, axes: state_perm) | coeffs
      ])

    vectorized_axes = x_t.vectorized_axes
    num_vectors = Enum.reduce(vectorized_axes, 1, fn {_, size}, acc -> size * acc end)
    batch_size = Enum.reduce(batch_shape, 1, &(&1 * &2))
    inner_axes = [condensed_vectors: num_vectors, batch: batch_size]
    state_inner_shape = state_t |> Nx.shape() |> Tuple.to_list() |> Enum.drop(length(batch_shape))

    x_v = Nx.revectorize(x_t, inner_axes, target_shape: {n})
    state_v = Nx.revectorize(state_t, inner_axes, target_shape: List.to_tuple(state_inner_shape))

    coeffs_v =
      Enum.map(coeffs, fn c ->
        c = Nx.revectorize(c, [condensed_vectors: num_vectors], target_shape: Nx.shape(c))
        [_x, c] = Nx.broadcast_vectors([x_v, c])
        c
      end)

    {y_v, final_state_v} = fun.(coeffs_v, x_v, state_v)

    y =
      y_v
      |> Nx.revectorize(vectorized_axes, target_shape: List.to_tuple(batch_shape ++ [n]))
      |> Nx.transpose(axes: inverse_permutation(perm))

    final_state =
      final_state_v
      |> Nx.revectorize(vectorized_axes,
        target_shape: List.to_tuple(batch_shape ++ state_inner_shape)
      )
      |> Nx.transpose(axes: inverse_permutation(state_perm))

    {y, final_state}
  end

  defp inverse_permutation(perm) do
    perm
    |> Enum.with_index()
    |> Enum.sort()
    |> Enum.map(fn {_, index} -> index end)
  end
end
