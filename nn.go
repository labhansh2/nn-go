package nn

import (
	"fmt"
	"math/rand"

	"nn/nnmath"
)

type NNSchema []uint16
type InitMethod int

const (
	ZERO InitMethod = iota
	RANDOM
	XAVIER
)

type NN struct {
	schema  NNSchema
	weights []nnmath.Matrix[float64]
	biases  []nnmath.Matrix[float64]
}

func NewNN(schema NNSchema, method InitMethod) *NN {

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
		schema:  schema,
		weights: weights,
		biases:  biases,
	}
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
		for row := uint16(0); row < w.M; row++ {
			out += "[ "
			for col := uint16(0); col < w.N; col++ {
				val, _ := w.Get(row, col)
				out += fmt.Sprintf("%8.4f ", val)
			}
			out += "]\n"
		}
		out += "\n"

		out += fmt.Sprintf("Biases (Layer %d):\n", i+2)
		b := nn.biases[i]
		for row := uint16(0); row < b.M; row++ {
			val, _ := b.Get(row, 0)
			out += fmt.Sprintf("[ %8.4f ]\n", val)
		}
		out += "\n"
	}

	return out
}
