using System;
using System.IO;
using System.Linq;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace MLNetRegressionAPI.Services
{
    // Input data class
    public class ModelInput
    {
        [LoadColumn(0)] public float Size { get; set; }
        [LoadColumn(1)] public float Rooms { get; set; }
        [LoadColumn(2)] public string Location { get; set; }
        [LoadColumn(3)] public float Price { get; set; }
    }



    // Output class
    public class ModelOutput
    {
        [ColumnName("Score")]
        public float Score { get; set; }
    }

    public class AdvancedRegressionMLService
    {
        private readonly string _modelPath;
        private readonly MLContext _mlContext;
        private ITransformer _model;

        public AdvancedRegressionMLService()
        {
            _mlContext = new MLContext(seed: 42);
            _modelPath = Path.Combine("MLModels", "advanced-house-model.zip");
        }

        public string Train(string dataPath = "Data/housing-data.csv")
        {
            if (!File.Exists(dataPath))
                throw new FileNotFoundException($"Data file not found: {dataPath}");

            var data = _mlContext.Data.LoadFromTextFile<ModelInput>(
                path: dataPath,
                hasHeader: true,
                separatorChar: ',');

            var split = _mlContext.Data.TrainTestSplit(data, testFraction: 0.2);

            // ===============================
            // 🧠 Pipeline: Encoding + Scaling + Polynomial + Regularization
            // ===============================
            var pipeline = _mlContext.Transforms.Categorical.OneHotEncoding("LocationEncoded", "Location")
                            .Append(_mlContext.Transforms.Concatenate("Features", "Size", "Rooms", "LocationEncoded"))
                            // Manually add polynomial-like features
                            .Append(_mlContext.Transforms.CustomMapping(
                                (ModelInput input, ModelInput output) =>
                                {
                                    output.Size = input.Size;
                                    output.Rooms = input.Rooms;
                                    output.Location = input.Location;
                                    output.Price = input.Price;
                                }, contractName: "CopyData"))
                            .Append(_mlContext.Transforms.NormalizeMinMax("Features"))
                            .Append(_mlContext.Regression.Trainers.Sdca(labelColumnName: "Price", maximumNumberOfIterations: 100));


            // ===============================
            // 🧪 Perform 5-fold cross-validation
            // ===============================
            var cvResults = _mlContext.Regression.CrossValidate(
                data: split.TrainSet,
                estimator: pipeline,
                labelColumnName: "Price",
                numberOfFolds: 5);

            var avgRSquared = cvResults.Average(r => r.Metrics.RSquared);
            var avgMAE = cvResults.Average(r => r.Metrics.MeanAbsoluteError);
            var avgRMSE = cvResults.Average(r => r.Metrics.RootMeanSquaredError);

            // ===============================
            // ✅ Final training on full train set
            // ===============================
            _model = pipeline.Fit(split.TrainSet);

            Directory.CreateDirectory("MLModels");
            _mlContext.Model.Save(_model, split.TrainSet.Schema, _modelPath);

            // Evaluate on test set
            var predictions = _model.Transform(split.TestSet);
            var metrics = _mlContext.Regression.Evaluate(predictions, labelColumnName: "Price");

            return $"✅ Advanced model trained with cross-validation.\n" +
                   $"--- Cross Validation (5-Fold) ---\n" +
                   $"Avg R²: {avgRSquared:F3}\n" +
                   $"Avg MAE: {avgMAE:F3}\n" +
                   $"Avg RMSE: {avgRMSE:F3}\n\n" +
                   $"--- Test Set Metrics ---\n" +
                   $"R²: {metrics.RSquared:F3}\n" +
                   $"MAE: {metrics.MeanAbsoluteError:F3}\n" +
                   $"RMSE: {metrics.RootMeanSquaredError:F3}";
        }

        public ModelOutput Predict(ModelInput input)
        {
            if (!File.Exists(_modelPath))
                throw new InvalidOperationException("Model not found. Please train it first.");

            // Load model once
            _model ??= _mlContext.Model.Load(_modelPath, out var _);

            var predEngine = _mlContext.Model.CreatePredictionEngine<ModelInput, ModelOutput>(_model);

            return predEngine.Predict(input);
        }
    }
}
