package nn

import (
	"errors"
	"fmt"

	"nn/nnmath"
)

type NNSchema []uint16
type InitMethod int
type InferenceMethod int

// todo: implement more init methods
const (
	ZERO InitMethod = iota
	RANDOM
	XAVIER
)

const (
	SILENT InferenceMethod = iota
	VERBOSE
	SUPER_VERBOSE
	ULTRA_VERBOSE
)

type NN struct {
	schema           NNSchema
	layerActivation  nnmath.ActivationFunction
	resultActivation nnmath.ActivationFunction
	weights          []nnmath.Matrix[float64]
	biases           []nnmath.Matrix[float64]
}

func NewNN(schema NNSchema, method InitMethod, layerActivation nnmath.ActivationFunction, resultActivation nnmath.ActivationFunction) *NN {

	weights := make([]nnmath.Matrix[float64], 0, len(schema)-1)
	biases := make([]nnmath.Matrix[float64], 0, len(schema)-1)

	for i := 0; i < len(schema)-1; i++ {

		var w *nnmath.Matrix[float64]
		var b *nnmath.Matrix[float64]

		switch method {
		case ZERO:

			w = nnmath.NewMatrix[float64](schema[i+1], schema[i], nnmath.MTX_RANDOM)
			b = nnmath.NewMatrix[float64](schema[i+1], 1, nnmath.MTX_RANDOM)

		case RANDOM:

			w = nnmath.NewMatrix[float64](schema[i+1], schema[i], nnmath.MTX_RANDOM)
			b = nnmath.NewMatrix[float64](schema[i+1], 1, nnmath.MTX_RANDOM)

		}

		weights = append(weights, *w)
		biases = append(biases, *b)
	}

	return &NN{
		schema:           schema,
		layerActivation:  layerActivation,
		resultActivation: resultActivation,
		weights:          weights,
		biases:           biases,
	}
}

// todo : load nn from a file
// func LoadNN(path string) (*NN, error) {}

// todo : save nn to a file
// func (net *NN) SaveNet(path string) error {}

func (net *NN) ForwardPass(a_1 nnmath.Matrix[float64], method InferenceMethod) ([]*nnmath.Matrix[float64], error) {
	if a_1.M != net.schema[0] || a_1.N != 1 {
		return nil, errors.New("input doesn't match the network schema")
	}

	// Collect and return activations at each layer, including input.
	activations := make([]*nnmath.Matrix[float64], 0, len(net.schema))
	var err error

	// Store a copy of the input activations.
	currentActivations := &a_1
	activations = append(activations, currentActivations)

	for i := 0; i < len(net.schema)-1; i++ {
		currentActivations, err = net.weights[i].Mul(currentActivations)
		if err != nil {
			return nil, err
		}

		currentActivations, err = net.biases[i].Add(currentActivations)
		if err != nil {
			return nil, err
		}

		if i < len(net.schema)-2 {
			currentActivations.ApplyActivationFunction(net.layerActivation)
		} else {
			currentActivations.ApplyActivationFunction(net.resultActivation)
		}

		activations = append(activations, currentActivations)

		switch method {
		case 1:
			fmt.Printf("A_%d: %v\n", i+1, currentActivations)
		case 2: // SUPER_VERBOSE
			fmt.Printf("A_%d: %+v\n", i+1, currentActivations)
		case 3: // ULTRA_VERBOSE
			fmt.Printf("A_%d: %#v\n", i+1, currentActivations)
		}
	}

	return activations, nil
}

func (net *NN) train(data []nnmath.Matrix[float64]) {}

func (net *NN) SingleBackPropRun(input nnmath.Matrix[float64], desired nnmath.Matrix[float64]) error {

	activations, err := net.ForwardPass(input, SILENT)
	cost := net.calculateCost(*activations[len(activations)-1], desired)

	if err != nil {
		return err
	}

	// use chain rule

	fmt.Println(cost)

	return nil
}

func (net *NN) calculateCost(output nnmath.Matrix[float64], desired nnmath.Matrix[float64]) float64 {

	output.Pow(2)
	desired.Pow(2)

	sq_diffs, _ := desired.Sub(&output)

	return sq_diffs.Sum() / float64(sq_diffs.M)

}

// Format implements fmt.Formatter for NN.
//
// Supported verbs:
//   - %s:  Form a - type info only: NN[3 4 2] [LayerAct: ReLU, ResultAct: Sigmoid]
//   - %v:  Form b - info + matrices in truncated form
//   - %+v: Form c - info + matrices in full formatted form
//   - %#v: Form d - info + matrices in raw form
func (net *NN) Format(f fmt.State, verb rune) {
	typeInfo := fmt.Sprintf("NN%v [LayerAct: %s, ResultAct: %s]",
		[]uint16(net.schema), net.layerActivation, net.resultActivation)

	switch verb {
	case 's':
		fmt.Fprint(f, typeInfo)
	case 'v':
		if f.Flag('#') {
			net.writeHeader(f)
			net.writeMatrices(f, "%#v")
		} else if f.Flag('+') {
			net.writeHeader(f)
			net.writeMatrices(f, "%+v")
		} else {
			net.writeHeader(f)
			net.writeMatrices(f, "%v")
		}
	default:
		fmt.Fprint(f, typeInfo)
	}
}

func (net *NN) writeHeader(f fmt.State) {
	fmt.Fprintf(f, "Schema: %v\n", []uint16(net.schema))
	fmt.Fprintf(f, "Layer Activation: %s\n", net.layerActivation)
	fmt.Fprintf(f, "Result Activation: %s\n", net.resultActivation)
}

func (net *NN) writeMatrices(f fmt.State, matrixFormat string) {
	for i := 0; i < len(net.schema)-1; i++ {
		fmt.Fprintf(f, "\nW_%d_%d: ", i+1, i+2)
		fmt.Fprintf(f, matrixFormat, &net.weights[i])

		fmt.Fprintf(f, "\nB_%d: ", i+2)
		fmt.Fprintf(f, matrixFormat, &net.biases[i])
	}
}

func (net *NN) String() string {
	return fmt.Sprintf("%s", net)
}
