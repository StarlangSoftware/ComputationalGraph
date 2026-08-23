package ComputationalGraph.Scheduler;

import java.io.Serializable;

public abstract class Scheduler implements Serializable {

    private double initialLearningRate;

    public Scheduler(double initialLearningRate) {
        this.initialLearningRate = initialLearningRate;
    }

    public Scheduler() {
        this.initialLearningRate = Double.NaN;
    }

    protected double getInitialLearningRate() {
        if (Double.isNaN(initialLearningRate)) {
            throw new IllegalArgumentException("Learning rate must be initialized first.");
        }
        return initialLearningRate;
    }

    protected void setInitialLearningRate(double initialLearningRate) {
        this.initialLearningRate = initialLearningRate;
    }

    public abstract double call(int epoch);
}
