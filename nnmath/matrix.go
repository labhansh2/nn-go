package nnmath

import (
	"errors"
)

type Number interface {
	~int | ~int64 | ~float64
}

type Matrix[T Number] struct {
	M, N   uint16
	values [][]T
}

func NewMatrix[T Number](m, n uint16) *Matrix[T] {

	vals := make([][]T, m)
	for i := range m {
		vals[i] = make([]T, n)
	}

	return &Matrix[T]{
		m, n, vals,
	}
}

func (mtx *Matrix[T]) Set(i, j uint16, val T) error {
	if i >= mtx.M || j >= mtx.N {
		return errors.New("matrix operation out of bound")
	}

	mtx.values[i][j] = val
	return nil
}

func (mtx *Matrix[T]) Get(i, j uint16) (T, error) {
	if i >= mtx.M || j >= mtx.N {
		return 0, errors.New("matrix operation out of bound")
	}

	return mtx.values[i][j], nil
}

func (m1 *Matrix[T]) Add(m2 *Matrix[T]) (*Matrix[T], error) {
	if m1.M != m2.M || m1.N != m2.N {
		return nil, errors.New("matrix operation invalid")
	}

	res := NewMatrix[T](m1.M, m1.N)

	for i := range m1.M {
		for j := range m1.N {
			res.values[i][j] = m1.values[i][j] + m2.values[i][j]
		}
	}

	return res, nil
}

// make this better later
func (m1 *Matrix[T]) Mul(m2 *Matrix[T]) (*Matrix[T], error) {

	if m1.N != m2.M {
		return nil, errors.New("matrix operation invalid")
	}

	res := NewMatrix[T](m1.M, m2.N)

	for i := range m1.M {
		for j := range m2.N {
			var sum T
			for k := range m1.N {
				sum += m1.values[i][k] * m2.values[j][k]
			}
			res.values[i][j] = sum
		}
	}

	return res, nil
}
