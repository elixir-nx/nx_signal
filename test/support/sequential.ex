defmodule NxSignal.Sequential do
  @moduledoc false
  # A sample-by-sample direct form II transposed loop: the reference the
  # scan-based filters are tested against.
  import Nx.Defn

  defn sosfilt(sos, x) do
    n = Nx.axis_size(x, 0)

    {_, y, _} =
      while {s = 0, y = x, sos}, s < Nx.axis_size(sos, 0) do
        b = sos[[s, 0..2]] / sos[[s, 3]]
        a = sos[[s, 3..5]] / sos[[s, 3]]
        zero = Nx.tensor(0, type: Nx.type(x))

        {_, out, _, _, _, _} =
          while {i = 0, out = y, z = Nx.broadcast(zero, {2}), y, b, a}, i < n do
            yi = b[0] * y[i] + z[0]
            z = Nx.stack([z[1] + b[1] * y[i] - a[1] * yi, b[2] * y[i] - a[2] * yi])
            {i + 1, Nx.put_slice(out, [i], Nx.reshape(yi, {1})), z, y, b, a}
          end

        {s + 1, out, sos}
      end

    y
  end
end
