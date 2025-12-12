using Microsoft.ML;
using Microsoft.ML.Data;

namespace MLNetRegressionAPI.Services
{
    public class HouseData
    {
        [LoadColumn(0)] public float Size { get; set; }
        [LoadColumn(1)] public float Rooms { get; set; }
        [LoadColumn(2)] public float Price { get; set; }
    }

    public class HousePrediction
    {
        [ColumnName("Score")] public float Price { get; set; }
    }

    public class RegressionMLService
    {
        private readonly string _modelPath = Path.Combine("MLModels", "house-price-model.zip");
        private readonly MLContext _mlContext;
        private ITransformer? _model;

        public RegressionMLService()
        {
            _mlContext = new MLContext(seed: 1);

            // Auto-load model if already trained
            if (File.Exists(_modelPath))
            {
                _model = _mlContext.Model.Load(_modelPath, out _);
            }
        }

        public string Train(string dataPath = "Data/regression-data.csv")
        {
            var data = _mlContext.Data.LoadFromTextFile<HouseData>(
                path: dataPath, hasHeader: true, separatorChar: ',');

            var split = _mlContext.Data.TrainTestSplit(data, testFraction: 0.2);

            var pipeline = _mlContext.Transforms.Concatenate("Features", "Size", "Rooms")
                .Append(_mlContext.Regression.Trainers.Sdca(labelColumnName: "Price", maximumNumberOfIterations: 100));

            _model = pipeline.Fit(split.TrainSet);

            // Save model
            Directory.CreateDirectory("MLModels");
            _mlContext.Model.Save(_model, split.TrainSet.Schema, _modelPath);

            var predictions = _model.Transform(split.TestSet);
            var metrics = _mlContext.Regression.Evaluate(predictions, labelColumnName: "Price");

            return $"✅ Model trained and saved. R²={metrics.RSquared:F3}, MAE={metrics.MeanAbsoluteError:F2}, RMSE={metrics.RootMeanSquaredError:F2}";
        }

        public float Predict(float size, float rooms)
        {
            if (_model == null)
                throw new InvalidOperationException("Model not trained or loaded.");

            var predEngine = _mlContext.Model.CreatePredictionEngine<HouseData, HousePrediction>(_model);

            var input = new HouseData { Size = size, Rooms = rooms };
            return predEngine.Predict(input).Price;
        }
    }
}
