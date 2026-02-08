package main

import (
	"fmt"

	"nn"
	"nn/nnmath"
)

func main() {
	// schema := nn.NNSchema{3, 5, 3}
	// net := nn.NewNN(schema, nn.NN_RANDOM, nnmath.ReLU, nnmath.Sigmoid)

	net, _ := nn.LoadNN("model1-test.nn")

	input_mtx := nnmath.NewMatrix[float64](3, 1, nnmath.MTX_ZERO)
	input_mtx.Set(0, 0, 0.11)
	input_mtx.Set(0, 1, 0.78)
	input_mtx.Set(0, 2, 0.00001)
	output_mtx := nnmath.NewMatrix[float64](3, 1, nnmath.MTX_ZERO)

	output_mtx.Set(0, 1, 1)

	net.SingleBackPropRun(*input_mtx, *output_mtx)

	fmt.Printf("%+v\n", net)

	// net.SaveNN("model1-test.nn")


	
}
