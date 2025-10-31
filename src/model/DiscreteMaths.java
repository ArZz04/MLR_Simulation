package model;

public class DiscreteMaths {

    // ------------------------------
    // Transponer matriz
    // ------------------------------
    public static double[][] transpose(double[][] matrix) {
        int rows = matrix.length;
        int cols = matrix[0].length;
        double[][] transposed = new double[cols][rows];

        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                transposed[j][i] = matrix[i][j];
            }
        }
        return transposed;
    }

    // ------------------------------
    // Multiplicar matrices
    // ------------------------------
    public static double[][] multiply(double[][] A, double[][] B) {
        int aRows = A.length;
        int aCols = A[0].length;
        int bCols = B[0].length;

        double[][] result = new double[aRows][bCols];

        for (int i = 0; i < aRows; i++) {
            for (int j = 0; j < bCols; j++) {
                for (int k = 0; k < aCols; k++) {
                    result[i][j] += A[i][k] * B[k][j];
                }
            }
        }
        return result;
    }

    // ------------------------------
    // Convertir vector (Y) en matriz columna
    // ------------------------------
    public static double[][] toColumnMatrix(double[] vector) {
        double[][] result = new double[vector.length][1];
        for (int i = 0; i < vector.length; i++) {
            result[i][0] = vector[i];
        }
        return result;
    }

    // ------------------------------
    // Invertir matriz cuadrada (usando método de Gauss-Jordan)
    // ------------------------------
    public static double[][] inverse(double[][] matrix) {
        int n = matrix.length;
        double[][] augmented = new double[n][2 * n];

        // Construir la matriz aumentada [A | I]
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                augmented[i][j] = matrix[i][j];
            }
            augmented[i][i + n] = 1;
        }

        // Aplicar eliminación de Gauss-Jordan
        for (int i = 0; i < n; i++) {
            double diagElement = augmented[i][i];
            if (diagElement == 0) {
                throw new ArithmeticException("No se puede invertir: pivote cero encontrado");
            }

            // Normalizar fila actual
            for (int j = 0; j < 2 * n; j++) {
                augmented[i][j] /= diagElement;
            }

            // Hacer ceros en las demás filas
            for (int k = 0; k < n; k++) {
                if (k != i) {
                    double factor = augmented[k][i];
                    for (int j = 0; j < 2 * n; j++) {
                        augmented[k][j] -= factor * augmented[i][j];
                    }
                }
            }
        }

        // Extraer la matriz inversa de la parte derecha
        double[][] inverse = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                inverse[i][j] = augmented[i][j + n];
            }
        }
        return inverse;
    }

}
