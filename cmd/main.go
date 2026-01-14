package main

import (
	"fmt"

	"nn"
)

func main() {
	n := nn.NewNN([]uint16{10, 10, 10}, nn.RANDOM)
	fmt.Println(n)
}