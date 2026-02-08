package nnmath

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
)

type Number interface {
	~int | ~int64 | ~float64
}

type MatrixInitialization int

const (
	MTX_ZERO MatrixInitialization = iota
	MTX_RANDOM
	MTX_IDENTITY
)

type Matrix[T Number] struct {
	M, N   uint16
	values [][]T
}

func NewMatrix[T Number](m, n uint16, initMethod MatrixInitialization) *Matrix[T] {
	if initMethod == MTX_IDENTITY && m != n {
		panic("Matrix initialization method IDENTITY requires a square matrix: m == n")
	} 

	vals := make([][]T, m)
	for i := uint16(0); i < m; i++ {
		vals[i] = make([]T, n)
		for j := uint16(0); j < n; j++ {
			switch initMethod {
			case MTX_ZERO:
				// do nothing, already zero-valued
			case MTX_RANDOM:
				var v T
				switch any(v).(type) {
				case float64:
					vals[i][j] = T(-1.0 + (1.0-(-1.0))*rand.Float64())
				case int:
					vals[i][j] = T(-100 + rand.Intn(201)) // 201 = (100-(-100)+1)
				case int64:
					vals[i][j] = T(int64(-100) + rand.Int63n(int64(201)))
				default:
					panic("MTX_RANDOM only supports float64, int, int64")
				}
			case MTX_IDENTITY:
				if i == j {
					var v T
					switch any(v).(type) {
					case float64:
						vals[i][j] = T(1.0)
					case int:
						vals[i][j] = T(1)
					case int64:
						vals[i][j] = T(int64(1))
					default:
						panic("MTX_IDENTITY only supports float64, int, int64")
					}
				}
			}
		}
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
		var zero T
		return zero, errors.New("matrix operation out of bound")
	}

	return mtx.values[i][j], nil
}

func (m1 *Matrix[T]) Add(m2 *Matrix[T]) (*Matrix[T], error) {
	if m1.M != m2.M || m1.N != m2.N {
		return nil, errors.New("matrix operation invalid: mtx.Add")
	}

	res := NewMatrix[T](m1.M, m1.N, MTX_ZERO)

	for i := range m1.M {
		for j := range m1.N {
			res.values[i][j] = m1.values[i][j] + m2.values[i][j]
		}
	}

	return res, nil
}

func (m1 *Matrix[T]) Sub(m2 *Matrix[T]) (*Matrix[T], error) {
	if m1.M != m2.M || m1.N != m2.N {
		return nil, errors.New("matrix operation invalid: mtx.Add")
	}

	res := NewMatrix[T](m1.M, m1.N, MTX_ZERO)

	for i := range m1.M {
		for j := range m1.N {
			res.values[i][j] = m1.values[i][j] - m2.values[i][j]
		}
	}

	return res, nil
}

// make this better later
func (m1 *Matrix[T]) Mul(m2 *Matrix[T]) (*Matrix[T], error) {

	if m1.N != m2.M {
		return nil, errors.New("matrix operation invalid: mtx.Mul")
	}

	res := NewMatrix[T](m1.M, m2.N, MTX_ZERO)

	for i := range m1.M {
		for j := range m2.N {
			var sum T
			for k := range m1.N {
				sum += m1.values[i][k] * m2.values[k][j]
			}
			res.values[i][j] = sum
		}
	}

	return res, nil
}

func (mtx *Matrix[T]) Sum() T {

	var res T

	for i := range mtx.M {
		for j := range mtx.N {
			res += mtx.values[i][j]
		}
	}

	return res
}

func (mtx *Matrix[T]) Pow(exp T) {
	for i := range mtx.M {
		for j := range mtx.N {
			v := mtx.values[i][j]
			mtx.values[i][j] = T(math.Pow(float64(v), float64(exp)))
		}
	}
}

func (mtx *Matrix[T]) ApplyActivationFunction(function ActivationFunction) {
	for i := uint16(0); i < mtx.M; i++ {
		for j := uint16(0); j < mtx.N; j++ {
			curr := mtx.values[i][j]
			mtx.values[i][j] = T(ApplyActivationToValue(function, float64(curr)))
		}
	}
}

// Format implements fmt.Formatter for Matrix.
//
// Supported verbs:
//   - %s:  Form a - type info only, e.g. "Matrix[5 x 5]float64"
//   - %v:  Form b - type info + truncated shape view with real numbers
//   - %+v: Form c - type info + full matrix, formatted nicely (2 decimals, borders)
//   - %#v: Form d - type info + raw full matrix (simple output)
//   - %e:  Encoded - pure data rows, space-separated values, no brackets/labels
func (mtx *Matrix[T]) Format(f fmt.State, verb rune) {
	typeInfo := fmt.Sprintf("Matrix[%d x %d]%T", mtx.M, mtx.N, mtx.values[0][0])

	switch verb {
	case 's':
		fmt.Fprint(f, typeInfo)
	case 'v':
		if f.Flag('#') {
			fmt.Fprintln(f, typeInfo)
			mtx.writeRawRows(f)
		} else if f.Flag('+') {
			fmt.Fprintln(f, typeInfo)
			mtx.writeFormattedRows(f)
		} else {
			fmt.Fprintln(f, typeInfo)
			mtx.writeTruncatedRows(f)
		}
	case 'e':
		mtx.writeEncodedRows(f)
	default:
		fmt.Fprint(f, typeInfo)
	}
}

const truncateThreshold = 6

func (mtx *Matrix[T]) writeTruncatedRows(f fmt.State) {
	truncateRows := mtx.M > truncateThreshold
	truncateCols := mtx.N > truncateThreshold

	var rowsToShow []uint16
	if truncateRows {
		rowsToShow = []uint16{0, 1, 2}
		rowsToShow = append(rowsToShow, mtx.M-2, mtx.M-1)
	} else {
		for i := uint16(0); i < mtx.M; i++ {
			rowsToShow = append(rowsToShow, i)
		}
	}

	var colsToShow []uint16
	if truncateCols {
		colsToShow = []uint16{0, 1, 2}
		colsToShow = append(colsToShow, mtx.N-2, mtx.N-1)
	} else {
		for j := uint16(0); j < mtx.N; j++ {
			colsToShow = append(colsToShow, j)
		}
	}

	for idx, i := range rowsToShow {
		if truncateRows && idx == 3 {
			fmt.Fprint(f, " ")
			for jdx := range colsToShow {
				if truncateCols && jdx == 3 {
					fmt.Fprint(f, "   ···")
				}
				fmt.Fprint(f, "      ⋮")
			}
			fmt.Fprintln(f)
		}

		fmt.Fprint(f, "│")
		for jdx, j := range colsToShow {
			if truncateCols && jdx == 3 {
				fmt.Fprint(f, "   ···")
			}
			fmt.Fprintf(f, " %6.2f", float64(mtx.values[i][j]))
		}
		fmt.Fprintln(f, " │")
	}
}

func (mtx *Matrix[T]) writeFormattedRows(f fmt.State) {
	for i := uint16(0); i < mtx.M; i++ {
		fmt.Fprint(f, "│")
		for j := uint16(0); j < mtx.N; j++ {
			fmt.Fprintf(f, " %6.2f", float64(mtx.values[i][j]))
		}
		fmt.Fprintln(f, " │")
	}
}

func (mtx *Matrix[T]) writeRawRows(f fmt.State) {
	for i := uint16(0); i < mtx.M; i++ {
		fmt.Fprint(f, "[")
		for j := uint16(0); j < mtx.N; j++ {
			if j > 0 {
				fmt.Fprint(f, " ")
			}
			fmt.Fprintf(f, "%v", mtx.values[i][j])
		}
		fmt.Fprintln(f, "]")
	}
}

func (mtx *Matrix[T]) writeEncodedRows(f fmt.State) {
	for i := uint16(0); i < mtx.M; i++ {
		for j := uint16(0); j < mtx.N; j++ {
			if j > 0 {
				fmt.Fprint(f, " ")
			}
			fmt.Fprintf(f, "%v", mtx.values[i][j])
		}
		fmt.Fprintln(f)
	}
}

func (mtx *Matrix[T]) String() string {
	return fmt.Sprintf("%s", mtx)
}
