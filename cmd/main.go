package main

import (
	"fmt"

	"nn"
	"nn/nnmath"
)

func main() {
	schema := nn.NNSchema{2, 3, 1}

	net := nn.NewNN(
		schema,
		nn.RANDOM,
		nnmath.ReLU,
		nnmath.Sigmoid,
	)

	fmt.Println(net)
}