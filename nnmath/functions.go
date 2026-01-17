package nnmath

import (
	"math"
)

type ActivationFunction int

// todo : add more functions
const (
	Sigmoid ActivationFunction = iota
	ReLU
	Linear
)

func F_Sigmoid(x float64) float64 {
	return 1 / (1 + math.Exp(-x))
}

func F_ReLU(x float64) float64 {
	if x > 0 {
		return x
	}
	return 0
}

func ApplyActivationToValue(function ActivationFunction, value float64) float64 {
	switch function {
	case Sigmoid:
		return F_Sigmoid(value)
	case ReLU:
		return F_ReLU(value)
	case Linear:
		return value

	default:
		return F_Sigmoid(value)
	}
}

func (af ActivationFunction) String() string {
	switch af {
	case Sigmoid:
		return "Sigmoid"
	case ReLU:
		return "ReLU"
	case Linear:
		return "Linear"
	default:
		return "Unknown"
	}
}
