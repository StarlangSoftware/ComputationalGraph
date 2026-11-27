package ComputationalGraph.Function;

import Math.Tensor;

import java.io.Serializable;
import java.util.Arrays;

public class Dropout implements Function, Serializable {

    private final double p;
    private final long seed;

    public Dropout(double p, long seed) {
        this.p = p;
        this.seed = seed;
    }

    private static long mix(long z) {
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }

    /**
     * Computes the dropout values for the given value tensor.
     * @param value The tensor whose values are to be computed.
     * @return Dropout(x) and mask.
     */
    @Override
    public FunctionResults calculate(Tensor value) {
        double[] input = value.getData();
        long state = 31 * seed + Arrays.hashCode(input);
        double multiplier = 1.0 / (1 - p);
        double[] values = new double[input.length];
        double[] mask = new double[input.length];
        for (int i = 0; i < input.length; i++) {
            state += 0x9E3779B97F4A7C15L;
            double r = (mix(state) >>> 11) * 0x1.0p-53;
            if (r >= p) {
                mask[i] = multiplier;
                values[i] = input[i] * multiplier;
            }
        }
        return new FunctionResults(new Tensor(values, value.getShape()), new Tensor(mask, value.getShape()));
    }

    /**
     * Calculates the derivative of the dropout.
     * @param value mask of the dropout.
     * @param backward Backward tensor.
     * @return Gradient value of the corresponding node.
     */
    @Override
    public Tensor derivative(Tensor value, Tensor backward) {
        return backward.hadamardProduct(value);
    }
}