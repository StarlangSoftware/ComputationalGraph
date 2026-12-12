package ComputationalGraph.Optimizer;

import java.io.Serializable;
import java.util.*;

import ComputationalGraph.Clipping.GradientClipping;
import ComputationalGraph.Node.ComputationalNode;
import ComputationalGraph.Scheduler.Scheduler;

public abstract class Optimizer implements Serializable {

    private final Scheduler scheduler;
    private final GradientClipping gradientClipping;
    private int epoch;

    public Optimizer(Scheduler scheduler, GradientClipping gradientClipping) {
        this.scheduler = scheduler;
        this.gradientClipping = gradientClipping;
        this.epoch = 0;
    }

    public Optimizer(Scheduler scheduler) {
        this.scheduler = scheduler;
        this.gradientClipping = null;
        this.epoch = 0;
    }

    /**
     * Updates the epoch of the optimizer.
     */
    public void incrementEpoch() {
        this.epoch++;
    }

    /**
     * Recursive helper function to update the values of learnable nodes.
     * @param visited A set of visited nodes.
     * @param node The current node being processed.
     */
    private void updateRecursive(HashSet<ComputationalNode> visited, ComputationalNode node) {
        visited.add(node);
        if (node.isLearnable()) {
            if (this.gradientClipping != null) {
                node.setBackward(this.gradientClipping.clip(node.getBackward()));
            }
            this.setGradients(node);
            node.updateValue();
        }
        for (int t = 0; t < node.childrenSize(); t++) {
            ComputationalNode child = node.getChild(t);
            if (!visited.contains(child)) {
                updateRecursive(visited, child);
            }
        }
    }

    /**
     * Sets the gradients (backward values) of the node.
     * @param node The node whose gradients are to be set.
     */
    protected abstract void setGradients(ComputationalNode node);

    /**
     * Updates the values of all learnable nodes in the graph.
     * @param leafNodes input nodes of the graph.
     */
    public void updateValues(ArrayList<ComputationalNode> leafNodes) {
        HashSet<ComputationalNode> visited = new HashSet<>();
        for (ComputationalNode node : leafNodes) {
            if (!visited.contains(node)) {
                updateRecursive(visited, node);
            }
        }
    }

    protected double getLearningRate() {
        return this.scheduler.call(this.epoch);
    }
}
