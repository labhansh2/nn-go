package main

import (
	// "fmt"

	"fmt"
	"math/rand"
	"nn"
	"nn/nnmath"
)

func main() {
	// schema := nn.NNSchema{10, 10, 10}
	schema := nn.NNSchema{10, 20, 1}

	net := nn.NewNN(
		schema,
		nn.RANDOM,
		nnmath.Linear,
		nnmath.Linear,
	)

	fmt.Println(net)

	mtx := nnmath.NewMatrix[float64](10, 1)
	for i := range 10 {
		mtx.Set(uint16(i), 0, rand.Float64())
	}

	res, err := net.ForwardPass(*mtx, nn.VERBOSE)

	if err != nil {
		fmt.Println(err)
	} else {
		fmt.Println(res)
	}
}