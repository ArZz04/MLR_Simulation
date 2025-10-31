package model;

public class MLR {

    private double[] betas; // B0, B1, B2

    public void fit(double[][] X, double[] Y) {
        // 1. Agregar columna de 1’s para el intercepto (B0)
        double[][] Xb = addIntercept(X);

        // 2. Calcular B = (Xᵀ X)^(-1) Xᵀ Y
        double[][] Xt = DiscreteMaths.transpose(Xb);
        double[][] XtX = DiscreteMaths.multiply(Xt, Xb);
        double[][] XtX_inv = DiscreteMaths.inverse(XtX);
        double[][] XtY = DiscreteMaths.multiply(Xt, DiscreteMaths.toColumnMatrix(Y));
        double[][] B = DiscreteMaths.multiply(XtX_inv, XtY);

        // 3. Guardar los coeficientes en el arreglo betas
        betas = new double[B.length];
        for (int i = 0; i < B.length; i++) {
            betas[i] = B[i][0];
        }
    }

    public double predict(double x1, double x2) {
        return betas[0] + betas[1] * x1 + betas[2] * x2;
    }

    public double[] getBetas() {
        return betas;
    }

    private double[][] addIntercept(double[][] X) {
        double[][] Xb = new double[X.length][X[0].length + 1];
        for (int i = 0; i < X.length; i++) {
            Xb[i][0] = 1;
            for (int j = 0; j < X[0].length; j++) {
                Xb[i][j + 1] = X[i][j];
            }
        }
        return Xb;
    }

    public static void calculateSR() {
        // Crear dataset con los 17 experimentos químicos
        DataSet data = new DataSet();

        // Crear el modelo y ajustarlo
        MLR model = new MLR();
        model.fit(data.getX(), data.getY());

        // Obtener los coeficientes
        double[] betas = model.getBetas();

        // Imprimir la ecuación de regresión múltiple con nombres de variables
        System.out.println("-----------------------------| MULTIPLE LINEAR REGRESSION |-----------------------------");
        System.out.println("Modelo teórico:     Y = B₀ + B₁X₁ + B₂X₂ + e");
        System.out.printf("Ecuación ajustada:  Ŷ = %.4f + %.4f(x₁: Factor1) + %.4f(x₂: Factor2)%n",
                betas[0], betas[1], betas[2]);

        // Interpretación de los coeficientes
        System.out.println("\nInterpretación:");
        System.out.printf("  B₀ = %.4f → Yield estimado cuando ambos factores son cero.%n", betas[0]);
        System.out.printf("  B₁ = %.4f → Cambio en yield por unidad de incremento en Factor 1 (manteniendo Factor 2 constante).%n", betas[1]);
        System.out.printf("  B₂ = %.4f → Cambio en yield por unidad de incremento en Factor 2 (manteniendo Factor 1 constante).%n", betas[2]);
        System.out.println("  e (error) = Y_real - Ŷ → Diferencia entre el valor real y el estimado.");

        // Simular 5 experimentos con valores nuevos para x1 y x2
        System.out.println("\nSimulación de Yield (predicciones):");
        double[][] simulaciones = {
                {40, 30},
                {45, 31},
                {50, 32},
                {60, 33},
                {70, 35}
        };

        for (double[] s : simulaciones) {
            double yPred = model.predict(s[0], s[1]);
            System.out.printf("  Para x₁ = %.2f y x₂ = %.2f → Ŷ = %.2f%n", s[0], s[1], yPred);
        }

        System.out.println("----------------------------------------------------------------------------------------");
    }
}
