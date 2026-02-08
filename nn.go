package nn

import (
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"

	"nn/nnmath"
)

type NNSchema []uint16
type InitMethod int
type InferenceMethod int

// todo: implement more init methods
const (
	NN_ZERO InitMethod = iota
	NN_RANDOM
	NN_XAVIER
)

const (
	SILENT InferenceMethod = iota
	VERBOSE
	SUPER_VERBOSE
	ULTRA_VERBOSE
)

type NN struct {
	schema                   NNSchema
	layerActivationFunction  nnmath.ActivationFunction
	resultActivationFunction nnmath.ActivationFunction
	weights                  []nnmath.Matrix[float64]
	biases                   []nnmath.Matrix[float64]
}

func NewNN(schema NNSchema, method InitMethod, layerActivation nnmath.ActivationFunction, resultActivation nnmath.ActivationFunction) *NN {

	weights := make([]nnmath.Matrix[float64], 0, len(schema)-1)
	biases := make([]nnmath.Matrix[float64], 0, len(schema)-1)

	for i := 0; i < len(schema)-1; i++ {

		var w *nnmath.Matrix[float64]
		var b *nnmath.Matrix[float64]

		// todo : need to implement more initialization methods
		switch method {
		case NN_ZERO:

			w = nnmath.NewMatrix[float64](schema[i+1], schema[i], nnmath.MTX_ZERO)
			b = nnmath.NewMatrix[float64](schema[i+1], 1, nnmath.MTX_ZERO)

		case NN_RANDOM:

			w = nnmath.NewMatrix[float64](schema[i+1], schema[i], nnmath.MTX_RANDOM)
			b = nnmath.NewMatrix[float64](schema[i+1], 1, nnmath.MTX_RANDOM)

		}

		weights = append(weights, *w)
		biases = append(biases, *b)
	}

	return &NN{
		schema:                   schema,
		layerActivationFunction:  layerActivation,
		resultActivationFunction: resultActivation,
		weights:                  weights,
		biases:                   biases,
	}
}

func (net *NN) SaveNN(path string) error {
	return os.WriteFile(path, []byte(net.Encode()), 0644)
}

func LoadNN(path string) (*NN, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return DecodeNN(string(data))
}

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
			currentActivations.ApplyActivationFunction(net.layerActivationFunction)
		} else {
			currentActivations.ApplyActivationFunction(net.resultActivationFunction)
		}

		activations = append(activations, currentActivations)

		switch method {
		case VERBOSE:
			fmt.Printf("A_%d: %v\n", i+1, currentActivations)
		case SUPER_VERBOSE:
			fmt.Printf("A_%d: %+v\n", i+1, currentActivations)
		case ULTRA_VERBOSE:
			fmt.Printf("A_%d: %#v\n", i+1, currentActivations)
		}
	}

	return activations, nil
}

func (net *NN) train(data []nnmath.Matrix[float64], stepSize float64) {}

func (net *NN) SingleBackPropRun(input nnmath.Matrix[float64], desired nnmath.Matrix[float64]) error {

	// biases_grad := make([]nnmath.Matrix[float64], 0, len(net.schema)-1)
	// weights_grad := make([]nnmath.Matrix[float64], 0, len(net.schema)-1)
	// activations_grad := make([]nnmath.Matrix[float64], 0, len(net.schema)-1)

	activations, err := net.ForwardPass(input, SILENT)
	cost := net.calculateCost(*activations[len(activations)-1], desired)
	fmt.Println(cost)

	if err != nil {
		return err
	}

	for i := len(net.schema) - 1; i >= 0; i-- {

	}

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
//   - %e:  Encoded - pure data, no labels/brackets (schema, activations, weights, biases)
func (net *NN) Format(f fmt.State, verb rune) {
	typeInfo := fmt.Sprintf("NN%v [LayerAct: %s, ResultAct: %s]",
		[]uint16(net.schema), net.layerActivationFunction, net.resultActivationFunction)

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
	case 'e':
		net.writeEncoded(f)
	default:
		fmt.Fprint(f, typeInfo)
	}
}

func (net *NN) writeHeader(f fmt.State) {
	fmt.Fprintf(f, "Schema: %v\n", []uint16(net.schema))
	fmt.Fprintf(f, "Layer Activation: %s\n", net.layerActivationFunction)
	fmt.Fprintf(f, "Result Activation: %s\n", net.resultActivationFunction)
}

func (net *NN) writeMatrices(f fmt.State, matrixFormat string) {
	for i := 0; i < len(net.schema)-1; i++ {
		fmt.Fprintf(f, "\nW_%d_%d: ", i+1, i+2)
		fmt.Fprintf(f, matrixFormat, &net.weights[i])

		fmt.Fprintf(f, "\nB_%d: ", i+2)
		fmt.Fprintf(f, matrixFormat, &net.biases[i])
	}
}

func (net *NN) writeEncoded(f fmt.State) {
	for i, s := range net.schema {
		if i > 0 {
			fmt.Fprint(f, " ")
		}
		fmt.Fprintf(f, "%d", s)
	}
	fmt.Fprintln(f)

	fmt.Fprintf(f, "%d\n", int(net.layerActivationFunction))
	fmt.Fprintf(f, "%d\n", int(net.resultActivationFunction))
	fmt.Fprintln(f)

	for i := 0; i < len(net.schema)-1; i++ {
		fmt.Fprintf(f, "%e", &net.weights[i])
		fmt.Fprintln(f)
		fmt.Fprintf(f, "%e", &net.biases[i])
		if i < len(net.schema)-2 {
			fmt.Fprintln(f)
		}
	}
}

func (net *NN) Encode() string {
	return fmt.Sprintf("%e", net)
}

func DecodeNN(encoded string) (*NN, error) {
	lines := strings.Split(encoded, "\n")

	for len(lines) > 0 && strings.TrimSpace(lines[len(lines)-1]) == "" {
		lines = lines[:len(lines)-1]
	}

	if len(lines) < 4 {
		return nil, errors.New("encoded nn: too few lines")
	}

	schemaParts := strings.Fields(lines[0])
	if len(schemaParts) < 2 {
		return nil, errors.New("encoded nn: schema must have at least 2 layers")
	}
	schema := make(NNSchema, len(schemaParts))
	for i, p := range schemaParts {
		v, err := strconv.ParseUint(p, 10, 16)
		if err != nil {
			return nil, fmt.Errorf("encoded nn: bad schema value %q: %w", p, err)
		}
		schema[i] = uint16(v)
	}

	layerAct, err := strconv.Atoi(strings.TrimSpace(lines[1]))
	if err != nil {
		return nil, fmt.Errorf("encoded nn: bad layer activation %q: %w", lines[1], err)
	}

	resultAct, err := strconv.Atoi(strings.TrimSpace(lines[2]))
	if err != nil {
		return nil, fmt.Errorf("encoded nn: bad result activation %q: %w", lines[2], err)
	}

	weights := make([]nnmath.Matrix[float64], 0, len(schema)-1)
	biases := make([]nnmath.Matrix[float64], 0, len(schema)-1)

	lineIdx := 4

	for i := 0; i < len(schema)-1; i++ {
		wRows := int(schema[i+1])
		wCols := int(schema[i])

		w := nnmath.NewMatrix[float64](schema[i+1], schema[i], nnmath.MTX_ZERO)
		for r := 0; r < wRows; r++ {
			if lineIdx >= len(lines) {
				return nil, fmt.Errorf("encoded nn: unexpected end at weight[%d] row %d", i, r)
			}
			vals := strings.Fields(lines[lineIdx])
			if len(vals) != wCols {
				return nil, fmt.Errorf("encoded nn: weight[%d] row %d expected %d cols, got %d", i, r, wCols, len(vals))
			}
			for c, vs := range vals {
				v, err := strconv.ParseFloat(vs, 64)
				if err != nil {
					return nil, fmt.Errorf("encoded nn: bad float %q: %w", vs, err)
				}
				w.Set(uint16(r), uint16(c), v)
			}
			lineIdx++
		}
		weights = append(weights, *w)

		lineIdx++

		bRows := int(schema[i+1])
		b := nnmath.NewMatrix[float64](schema[i+1], 1, nnmath.MTX_ZERO)
		for r := 0; r < bRows; r++ {
			if lineIdx >= len(lines) {
				return nil, fmt.Errorf("encoded nn: unexpected end at bias[%d] row %d", i, r)
			}
			v, err := strconv.ParseFloat(strings.TrimSpace(lines[lineIdx]), 64)
			if err != nil {
				return nil, fmt.Errorf("encoded nn: bad float %q: %w", lines[lineIdx], err)
			}
			b.Set(uint16(r), 0, v)
			lineIdx++
		}
		biases = append(biases, *b)

		if i < len(schema)-2 {
			lineIdx++
		}
	}

	return &NN{
		schema:                   schema,
		layerActivationFunction:  nnmath.ActivationFunction(layerAct),
		resultActivationFunction: nnmath.ActivationFunction(resultAct),
		weights:                  weights,
		biases:                   biases,
	}, nil
}

func (net *NN) String() string {
	return fmt.Sprintf("%s", net)
}
