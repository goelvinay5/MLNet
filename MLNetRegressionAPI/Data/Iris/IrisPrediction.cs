using Microsoft.ML.Data;

namespace MLNetRegressionAPI.Data.Iris
{
    public class IrisPrediction
    {
        [ColumnName("PredictedLabel")] public string PredictedLabel;
        public float[] Score;
    }
}
