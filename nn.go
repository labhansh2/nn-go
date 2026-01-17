package nn

import (
	"errors"
	"fmt"
	"math/rand"

	"nn/nnmath"
)

type NNSchema []uint16
type InitMethod int
type InferenceMethod int

const (
	ZERO InitMethod = iota
	RANDOM
	XAVIER
)

const (
	SILENT InferenceMethod = iota
	VERBOSE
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
		w := nnmath.NewMatrix[float64](schema[i], schema[i+1])
		b := nnmath.NewMatrix[float64](schema[i+1], 1)

		if method == RANDOM {
			for k := uint16(0); k < w.M; k++ {
				b.Set(k, 0, rand.Float64()*2-1)
				for l := uint16(0); l < w.N; l++ {
					w.Set(k, l, rand.Float64()*2-1)
				}
			}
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

func (nn *NN) ForwardPass(a_1 nnmath.Matrix[float64], method InferenceMethod) (*nnmath.Matrix[float64], error) {
	if a_1.M != nn.schema[0] || a_1.N != 1 {
		return nil, errors.New("input doesn't match the network schema")
	}

	var currentActivations *nnmath.Matrix[float64] = &a_1
	var err error

	if method == VERBOSE {
		fmt.Println(currentActivations)
	}

	for i := 0; i < len(nn.schema)-1; i++ {
		// activations * weights
		currentActivations, err = currentActivations.Mul(&nn.weights[i])
		if err != nil {
			return nil, err
		}

		// activation + biases
		currentActivations, err = currentActivations.Add(&nn.biases[i])
		if err != nil {
			return nil, err
		}

		// apply activation function
		if i < len(nn.schema)-2 {
			currentActivations.ApplyActivationFunction(nn.layerActivation)
		} else {
			currentActivations.ApplyActivationFunction(nn.resultActivation)
		}

		if method == VERBOSE {
			fmt.Println(currentActivations)
		}
	}

	if method == SILENT {
		fmt.Println(currentActivations)
	}

	return currentActivations, nil
}

func (nn *NN) String() string {
	out := ""

	out += fmt.Sprintf("Layer 1 (%d):\n", nn.schema[0])
	for i := uint16(0); i < nn.schema[0]; i++ {
		out += fmt.Sprintf("[ x%d ]\n", i+1)
	}
	out += "\n"

	for i := 0; i < len(nn.schema)-1; i++ {
		out += fmt.Sprintf("Weights (Layer %d -> Layer %d):\n", i+1, i+2)
		w := nn.weights[i]
		out += w.String() + "\n"

		out += fmt.Sprintf("Biases (Layer %d):\n", i+2)
		b := nn.biases[i]
		out += b.String() + "\n"
	}

	out += fmt.Sprintf("Layer Activation: %v\n", nn.layerActivation)
	out += fmt.Sprintf("Result Activation: %v\n", nn.resultActivation)

	return out
}
