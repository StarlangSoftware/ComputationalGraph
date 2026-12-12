package ComputationalGraph;

import Classification.Performance.ClassificationPerformance;
import ComputationalGraph.Function.*;
import ComputationalGraph.Node.*;
import Math.Tensor;

import java.io.*;
import java.util.*;

public abstract class ComputationalGraph implements Serializable {

    private ComputationalNode outputNode;
    private final ArrayList<ComputationalNode> inputNodes;
    private ArrayList<ComputationalNode> leafNodes;
    protected final NeuralNetworkParameter parameters;

    public ComputationalGraph(NeuralNetworkParameter parameters) {
        this.inputNodes = new ArrayList<>();
        this.parameters = parameters;
    }

    /**
     * Trains the computational graph using the given training set and parameters.
     * @param trainSet The training set.
     */
    public abstract void train(ArrayList<Tensor> trainSet);

    /**
     * Tests the computational graph on the given test set.
     * @param testSet The test set.
     * @return The classification performance of the computational graph on the test set.
     */
    public abstract ClassificationPerformance test(ArrayList<Tensor> testSet);

    /**
     * Computes the output values for a given tensor in the computational graph.
     * @param outputValue The tensor from which output values are to be computed.
     * @return A list of double values representing the computed output of the tensor.
     */
    protected abstract ArrayList<Double> getOutputValue(Tensor outputValue);

    /**
     * Randomly shuffles the elements within the provided list of tensors.
     * @param tensors The list of tensors to be shuffled.
     * @param random  The instance of Random used to generate random indices for shuffling.
     */
    protected void shuffle(ArrayList<Tensor> tensors, Random random) {
        int size = tensors.size();
        for (int j = 0; j < size; j++) {
            int i1 = random.nextInt(size);
            int i2 = random.nextInt(size);
            Tensor tmp = tensors.get(i1);
            tensors.set(i1, tensors.get(i2));
            tensors.set(i2, tmp);
        }
    }

    /**
     * Adds an input node to the computational graph.
     * @param node The input computational node to be added.
     */
    protected void addInputNode(ComputationalNode node) {
        inputNodes.add(node);
    }

    /**
     * Retrieves the input node from the computational graph at the specified index.
     * @param index The index of the input node to retrieve.
     * @return The input computational node located at the specified index.
     */
    protected ComputationalNode getInputNode(int index) {
        return inputNodes.get(index);
    }

    /**
     * Retrieves the size of the input nodes in the computational graph.
     * @return The number of input nodes present in the computational graph.
     */
    protected int inputNodeCount() {
        return inputNodes.size();
    }

    protected ComputationalNode addEdge(ComputationalNode first, Object second, boolean isBiased) {
        if (second instanceof Function) {
            ComputationalNode newNode = new FunctionNode(isBiased, (Function) second);
            first.add(newNode);
            return newNode;
        } else if (second instanceof FunctionCombiner) {
            return ((FunctionCombiner) second).addEdge(first, isBiased);
        } else {
            ComputationalNode newNode;
            if (second instanceof MultiplicationNode) {
                newNode = new MultiplicationNode(false, isBiased, ((MultiplicationNode) second).isHadamard(), first);
            } else {
                throw new IllegalArgumentException("Illegal Type of Object: second");
            }
            first.add(newNode);
            ((ComputationalNode) second).add(newNode);
            return newNode;
        }
    }

    protected ComputationalNode addEdge(ComputationalNode first, Object second) {
        return addEdge(first, second, false);
    }

    /**
     * Adds a loss to the computational graph based on the provided output node.
     * Initializes a class label node for use in the loss computation and determines all leaf nodes
     * in the subgraph stemming from the loss node.
     * @param outputNode The output node of the computational graph, for which loss needs to be added.
     * @return The class label node associated with the added loss.
     */
    protected ComputationalNode addLoss(ComputationalNode outputNode) {
        ComputationalNode classLabelNode = new ComputationalNode();
        this.outputNode = outputNode;
        ComputationalNode lossNode = parameters.getLossFunction().addLoss(outputNode, classLabelNode, parameters.getBatchDimension());
        this.leafNodes = new ArrayList<>();
        ArrayList<ComputationalNode> queue = new ArrayList<>();
        HashSet<ComputationalNode> visited = new HashSet<>();
        queue.add(lossNode);
        while (!queue.isEmpty()) {
            ComputationalNode currentNode = queue.remove(0);
            if (currentNode.parentsSize() == 0) {
                leafNodes.add(currentNode);
            }
            for (int i = 0; i < currentNode.parentsSize(); i++) {
                ComputationalNode parent = currentNode.getParent(i);
                if (!visited.contains(parent)) {
                    visited.add(parent);
                    queue.add(parent);
                }
            }
        }
        return classLabelNode;
    }

    protected ComputationalNode addEdge(ComputationalNode first, ComputationalNode second, boolean isBiased, boolean isHadamard) {
        ComputationalNode newNode = new MultiplicationNode(false, isBiased, isHadamard, first);
        first.add(newNode);
        second.add(newNode);
        return newNode;
    }

    protected ComputationalNode addAdditionEdge(ComputationalNode first, ComputationalNode second, boolean isBiased) {
        ComputationalNode newNode = new ComputationalNode(false, isBiased);
        first.add(newNode);
        second.add(newNode);
        return newNode;
    }

    /**
     * Concatenates the given nodes along the given dimension.
     * @param nodes List of nodes to be concatenated.
     * @param dimension Dimension along which the nodes need to be concatenated.
     * @return A new node that connects to the given nodes.
     */
    protected ComputationalNode concatEdges(ArrayList<ComputationalNode> nodes, int dimension) {
        ConcatenatedNode newNode = new ConcatenatedNode(dimension);
        for (ComputationalNode node : nodes) {
            node.add(newNode);
            newNode.addNode(node);
        }
        return newNode;
    }

    /**
     * Recursive helper function to perform depth-first search for topological sorting.
     * @param node The current node being processed.
     * @param visited A set of visited nodes.
     * @return A list representing the partial topological order.
     */
    private LinkedList<ComputationalNode> sortRecursive(ComputationalNode node, HashSet<ComputationalNode> visited) {
        LinkedList<ComputationalNode> queue = new LinkedList<>();
        visited.add(node);
        for (int i = 0; i < node.childrenSize(); i++) {
            ComputationalNode child = node.getChild(i);
            if (!visited.contains(child)) {
                queue.addAll(sortRecursive(child, visited));
            }
        }
        queue.offer(node);
        return queue;
    }

    /**
     * Performs topological sorting on the computational graph.
     * @return A list representing the topological order of the nodes.
     */
    private LinkedList<ComputationalNode> topologicalSort() {
        LinkedList<ComputationalNode> sortedList = new LinkedList<>();
        HashSet<ComputationalNode> visited = new HashSet<>();
        for (ComputationalNode node : leafNodes) {
            if (!visited.contains(node)) {
                LinkedList<ComputationalNode> queue = sortRecursive(node, visited);
                while (!queue.isEmpty()) {
                    sortedList.offerLast(queue.pollFirst());
                }
            }
        }
        return sortedList;
    }

    /**
     * Recursive helper function to clear the values and gradients of nodes.
     */
    private void clearRecursive(HashSet<ComputationalNode> visited, ComputationalNode node) {
        visited.add(node);
        if (!node.isLearnable()) {
            node.setValue(null);
        }
        node.setBackward(null);
        for (int i = 0; i < node.childrenSize(); i++) {
            ComputationalNode child = node.getChild(i);
            if (!visited.contains(child)) {
                clearRecursive(visited, child);
            }
        }
    }

    /**
     * Clears the values and gradients of all nodes in the graph.
     */
    private void clear() {
        HashSet<ComputationalNode> visited = new HashSet<>();
        for (ComputationalNode node : leafNodes) {
            if (!visited.contains(node)) {
                clearRecursive(visited, node);
            }
        }
    }

    /**
     * Swaps the last two dimensions of the Tensor.
     * @param length dimension size.
     */
    private int[] transposeAxes(int length) {
        int[] axes = new int[length];
        for (int i = 0; i < axes.length - 2; i++) {
            axes[i] = i;
        }
        axes[axes.length - 1] = axes.length - 2;
        axes[axes.length - 2] = axes.length - 1;
        return axes;
    }

    /**
     * Calculates the derivative of the child node with respect to the parent node.
     * @param node Parent node.
     * @param child Child node.
     * @return The gradient tensor.
     */
    private Tensor calculateDerivative(ComputationalNode node, ComputationalNode child) {
        if (child.parentsSize() == 0) {
            return null;
        }
        if (child instanceof FunctionNode) {
            return ((FunctionNode) child).derivative();
        } else {
            Tensor backward;
            if (child.isBiased()) {
                backward = ComputationalNode.getBiasedPartial(child.getBackward());
            } else {
                backward = child.getBackward();
            }
            if (child instanceof ConcatenatedNode) {
                int dimension = ((ConcatenatedNode) child).getDimension();
                int index = ((ConcatenatedNode) child).getIndex(node);
                int offset = 0;
                for (int p = 0; p < index; p++) {
                    offset += child.getParent(p).getValue().getShape()[dimension];
                }
                int[] shape = node.getValue().getShape().clone();
                int inner = 1;
                for (int i = dimension + 1; i < shape.length; i++) {
                    inner *= shape[i];
                }
                int blockSize = shape[dimension] * inner;
                int totalSize = backward.getShape()[dimension] * inner;
                double[] childValues = backward.getData();
                double[] newValues = new double[node.getValue().getData().length];
                int target = 0;
                for (int start = offset * inner; start < childValues.length; start += totalSize) {
                    System.arraycopy(childValues, start, newValues, target, blockSize);
                    target += blockSize;
                }
                return new Tensor(newValues, shape);
            } else {
                if (child instanceof MultiplicationNode) {
                    ComputationalNode left = child.getParent(0);
                    ComputationalNode right = child.getParent(1);
                    if (left == node) {
                        Tensor rightValue = right.getValue();
                        if (((MultiplicationNode) child).isHadamard()) {
                            return rightValue.hadamardProduct(backward);
                        }
                        return backward.multiply(rightValue.transpose(transposeAxes(rightValue.getShape().length)));
                    }
                    Tensor leftValue = left.getValue();
                    if (((MultiplicationNode) child).isHadamard()) {
                        return leftValue.hadamardProduct(backward);
                    }
                    if (leftValue != null && backward != null) {
                        return leftValue.transpose(transposeAxes(leftValue.getShape().length)).multiply(backward);
                    }
                    throw new NullPointerException("Backward and/or left child values are null.");
                }
                return backward;
            }
        }
    }

    /**
     * Reduces a gradient to the shape of the node it belongs to. If the node was broadcast in the forward pass,
     * its gradient is larger than its value. In that case, the gradient elements that correspond to the same
     * value element are summed along every dimension where the value has size 1.
     * @param gradient The gradient tensor, possibly with a broadcast (larger) shape.
     * @param v The shape of the node's value. It must have the same number of dimensions as the gradient, and each
     *          dimension must be either 1 or equal to the corresponding dimension of the gradient.
     * @return A gradient tensor with shape v. The given gradient itself is returned if the shapes are already equal.
     */
    private Tensor sumToShape(Tensor gradient, int[] v) {
        int[] b = gradient.getShape();
        if (Arrays.equals(b, v)) {
            return gradient;
        }
        int size = 1;
        for (int d : v) {
            size *= d;
        }
        double[] data = gradient.getData();
        double[] values = new double[size];
        for (int j = 0; j < data.length; j++) {
            int rest = j, target = 0, stride = 1;
            for (int d = v.length - 1; d >= 0; d--) {
                int position = rest % b[d];
                rest /= b[d];
                if (v[d] != 1) {
                    target += position * stride;
                    stride *= v[d];
                }
            }
            values[target] += data[j];
        }
        return new Tensor(values, v.clone());
    }

    /**
     * Performs backpropagation on the computational graph.
     */
    protected void backpropagation() {
        LinkedList<ComputationalNode> sortedNodes = topologicalSort();
        if (sortedNodes.isEmpty()) return;
        ComputationalNode outputNode = sortedNodes.remove(0);
        double[] backward = new double[outputNode.getValue().getData().length];
        Arrays.fill(backward, 1.0);
        outputNode.setBackward(new Tensor(backward, outputNode.getValue().getShape()));
        while (!sortedNodes.isEmpty()) {
            ComputationalNode node = sortedNodes.remove(0);
            if (node.childrenSize() > 0) {
                for (int i = 0; i < node.childrenSize(); i++) {
                    ComputationalNode child = node.getChild(i);
                    Tensor derivative = calculateDerivative(node, child);
                    if (derivative != null) {
                        derivative = sumToShape(derivative, node.getValue().getShape());
                        if (node.getBackward() == null) {
                            node.setBackward(derivative);
                        } else {
                            node.setBackward(node.getBackward().add(derivative));
                        }
                    }
                }
            }
        }
        this.parameters.getOptimizer().updateValues(this.leafNodes);
        clear();
    }

    /**
     * Add a bias term to the node's value by appending a column of ones.
     * @param tensor The node whose value needs to be biased.
     */
    private void getBiased(ComputationalNode tensor) {
        int lastDimensionSize = tensor.getValue().getShape()[tensor.getValue().getShape().length - 1];
        ArrayList<Double> values = new ArrayList<>();
        double[] oldValues = tensor.getValue().getData();
        for (int i = 0; i < oldValues.length; i++) {
            values.add(oldValues[i]);
            if ((i + 1) % lastDimensionSize == 0) {
                values.add(1.0);
            }
        }
        int[] shape = new int[tensor.getValue().getShape().length];
        for (int i = 0; i < shape.length; i++) {
            if (i == shape.length - 1) {
                shape[i] = tensor.getValue().getShape()[i] + 1;
            } else {
                shape[i] = tensor.getValue().getShape()[i];
            }
        }
        Tensor biasedValue = new Tensor(values, shape);
        tensor.setValue(biasedValue);
    }

    /**
     * Perform a forward pass and return predicted class indices.
     * @return A list of predicted class indices.
     */
    protected ArrayList<Double> predict() {
        ArrayList<Double> classLabels = forwardCalculation(false);
        clear();
        return classLabels;
    }

    /**
     * Perform a forward pass for the training phase.
     * @return A list of predicted class indices.
     */
    protected ArrayList<Double> forwardCalculation() {
        return forwardCalculation(true);
    }

    /**
     * Perform a forward pass through the computational graph.
     * @param isTraining indicates whether the forward pass is for training or inference.
     * @return A list of predicted class indices.
     */
    private ArrayList<Double> forwardCalculation(boolean isTraining) {
        LinkedList<ComputationalNode> sortedNodes = topologicalSort();
        if (sortedNodes.isEmpty()) return new ArrayList<>();
        HashMap<ComputationalNode, ComputationalNode[]> concatenatedNodeMap = new HashMap<>();
        HashMap<ComputationalNode, Integer> counterMap = new HashMap<>();
        while (sortedNodes.size() > 1) {
            ComputationalNode currentNode = sortedNodes.removeLast();
            if (currentNode.isBiased()) {
                getBiased(currentNode);
            }
            if (currentNode.getValue() == null) {
                throw new IllegalArgumentException("leaf node's value must be initialized first.");
            }
            if (currentNode.childrenSize() > 0) {
                if (currentNode.equals(outputNode) && !isTraining) {
                    break;
                }
                for (int t = 0; t < currentNode.childrenSize(); t++) {
                    ComputationalNode child = currentNode.getChild(t);
                    if (child.getValue() == null) {
                        if (child instanceof FunctionNode) {
                            Tensor currentValue = currentNode.getValue();
                            if (((FunctionNode) child).isDropout()) {
                                if (isTraining) {
                                    ((FunctionNode) child).calculate(currentValue);
                                } else {
                                    child.setValue(new Tensor(currentValue.getData(), currentValue.getShape()));
                                }
                            } else {
                                ((FunctionNode) child).calculate(currentValue);
                            }
                        } else {
                            if (child instanceof ConcatenatedNode) {
                                if (!concatenatedNodeMap.containsKey(child)) {
                                    concatenatedNodeMap.put(child, new ComputationalNode[child.parentsSize()]);
                                }
                                concatenatedNodeMap.get(child)[((ConcatenatedNode) child).getIndex(currentNode)] = currentNode;
                                if (!counterMap.containsKey(child)) {
                                    counterMap.put(child, 0);
                                }
                                counterMap.put(child, counterMap.get(child) + 1);
                                if (child.parentsSize() == counterMap.get(child)) {
                                    child.setValue(concatenatedNodeMap.get(child)[0].getValue());
                                    for (int i = 1; i < concatenatedNodeMap.get(child).length; i++) {
                                        child.setValue(child.getValue().concat(concatenatedNodeMap.get(child)[i].getValue(), ((ConcatenatedNode) child).getDimension()));
                                    }
                                }
                            } else {
                                child.setValue(currentNode.getValue());
                            }
                        }
                    } else {
                        if (child instanceof MultiplicationNode) {
                            Tensor childValue = child.getValue();
                            Tensor currentValue = currentNode.getValue();
                            if (((MultiplicationNode) child).isHadamard()) {
                                child.setValue(childValue.hadamardProduct(currentValue));
                            } else if (!((MultiplicationNode) child).getPriorityNode().equals(currentNode)) {
                                child.setValue(childValue.multiply(currentValue));
                            } else {
                                child.setValue(currentValue.multiply(childValue));
                            }
                        } else {
                            Tensor result = child.getValue();
                            Tensor currentValue = currentNode.getValue();
                            child.setValue(result.add(currentValue));
                        }
                    }
                }
            }
        }
        return getOutputValue(this.outputNode.getValue());
    }

    /**
     * The save method takes a file name as an input and writes the model to that file.
     * @param fileName File name.
     */
    public void save(String fileName) {
        FileOutputStream outFile;
        ObjectOutputStream outObject;
        try {
            outFile = new FileOutputStream(fileName);
            outObject = new ObjectOutputStream(outFile);
            outObject.writeObject(this);
        } catch (IOException ignored) {
            System.out.println("Object could not be saved.");
        }
    }

    /**
     * The loadModel method takes a file name as an input and loads the {@link ComputationalGraph} related to that file.
     * @param fileName File name.
     */
    public static ComputationalGraph loadModel(String fileName) {
        FileInputStream inFile;
        ObjectInputStream inObject;
        try {
            inFile = new FileInputStream(fileName);
            inObject = new ObjectInputStream(inFile);
            return (ComputationalGraph) inObject.readObject();
        } catch (IOException | ClassNotFoundException e) {
            return null;
        }
    }
}