package main

import (
	"fmt"

	"nn"
	"nn/nnmath"
)

func main() {
	mtx := nnmath.NewMatrix[float64](10, 1, nnmath.MTX_RANDOM)
	fmt.Printf("%+v\n", mtx);

	mtx2 := nnmath.NewMatrix[float64](10, 1, nnmath.MTX_RANDOM)
	mtx2.Set(0, 0, 1)

	schema := nn.NNSchema{10, 20, 10}
	net := nn.NewNN(schema, nn.RANDOM, nnmath.ReLU, nnmath.Sigmoid)

	fmt.Printf("%v\n", net)

	// s, e := net.ForwardPass(*mtx, nn.SILENT)

	// // if e != nil {
	// // 	fmt.Println(e)
	// // } else {
	// // 	fmt.Println("Final Activation:")
	// // 	fmt.Println(s[len(s)-1])
	// // }

	net.SingleBackPropRun(*mtx, *mtx2)

	

}
