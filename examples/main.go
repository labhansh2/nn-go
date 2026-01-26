package main

import (
	"fmt"
	"math/rand"

	// "nn"
	"nn/nnmath"
)

func main() {
	mtx := nnmath.NewMatrix[float64](8, 2)
	for i := range 10 {
		mtx.Set(uint16(i), 0, rand.Float64())
	}

	fmt.Println(mtx)

	// schema := nn.NNSchema{10, 20, 10}
	// net := nn.NewNN(schema, nn.RANDOM, nnmath.ReLU, nnmath.Sigmoid)

	// fmt.Printf("%v\n", net)

	// s, e := net.ForwardPass(*mtx, nn.SUPER_VERBOSE)

	// if e != nil {
	// 	fmt.Println(e)
	// } else {
	// 	fmt.Println("Final Activation:")
	// 	fmt.Println(s[len(s)-1])
	// }

}
