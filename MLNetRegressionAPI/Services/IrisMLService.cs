using Microsoft.ML;
using Microsoft.ML.Data;
using MLNetRegressionAPI.Data.Iris;

namespace MLNetRegressionAPI.Services
{

    public class IrisPrediction
    {
        [ColumnName("PredictedLabel")] public string PredictedLabels;
    }

    public class IrisMLService
    {
        private readonly MLContext _mlContext;
        private ITransformer? _model;
        private readonly string _modelPath = Path.Combine("MLModels", "iris-model.zip");

        public IrisMLService()
        {
            _mlContext = new MLContext(seed: 1);

            // Auto-load saved model if exists
            if (File.Exists(_modelPath))
            {
                _model = _mlContext.Model.Load(_modelPath, out _);
            }
        }

        public string Train(string dataPath = "Data/iris-data.csv")
        {
            var data = _mlContext.Data.LoadFromTextFile<IrisData>(dataPath, separatorChar: ',', hasHeader: false);

            var pipeline = _mlContext.Transforms.Conversion.MapValueToKey("Label")
                .Append(_mlContext.Transforms.Concatenate("Features", "SepalLength", "SepalWidth", "PetalLength", "PetalWidth"))
                .Append(_mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy())
                .Append(_mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            _model = pipeline.Fit(data);

            // Save model
            Directory.CreateDirectory("MLModels");
            _mlContext.Model.Save(_model, data.Schema, _modelPath);

            return "✅ Iris model trained and saved successfully.";
        }

        public string Predict(float sl, float sw, float pl, float pw)
        {
            if (_model == null)
                throw new InvalidOperationException("Model not trained or loaded.");

            var predEngine = _mlContext.Model.CreatePredictionEngine<IrisData, IrisPrediction>(_model);

            var sample = new IrisData
            {
                SepalLength = sl,
                SepalWidth = sw,
                PetalLength = pl,
                PetalWidth = pw
            };

            var prediction = predEngine.Predict(sample);
            return prediction.PredictedLabels;
        }
    }
}
