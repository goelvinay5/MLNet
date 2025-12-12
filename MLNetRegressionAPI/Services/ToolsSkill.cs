using Microsoft.SemanticKernel;

namespace MLNetRegressionAPI.Services
{
    public class ToolsSkill
    {
        [KernelFunction]
        public string Calculator(string expression)
        {
            try
            {
                var result = new System.Data.DataTable().Compute(expression, "");
                return result.ToString();
            }
            catch (Exception ex)
            {
                return $"Error: {ex.Message}";
            }
        }
    }
}
