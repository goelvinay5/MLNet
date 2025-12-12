using Microsoft.AspNetCore.Mvc;
using Microsoft.SemanticKernel;
using MLNetRegressionAPI.Services;

namespace MLNetRegressionAPI.Controllers
{
    [ApiController]
    [Route("api/[controller]")]
    public class AgentController : ControllerBase
    {
        private readonly Kernel _kernel;

        public AgentController(Kernel kernel)
        {
            _kernel = kernel;
        }

        [HttpPost("ask")]
        public async Task<IActionResult> Ask([FromBody] AgentRequest req)
        {
            var function = _kernel.CreateFunctionFromPrompt(@"
                                                    You are an intelligent agent.

                                                    If a calculation is needed, reply strictly with:
                                                    ACTION: Calculator[<expression>]

                                                    Otherwise answer normally.

                                                    User: {{$input}}
                                                    ");

            var result = await function.InvokeAsync(_kernel, new() { ["input"] = req.Input });
            var output = result.ToString().Trim();

            // Tool call detection
            if (output.StartsWith("ACTION: Calculator["))
            {
                var expr = output
                    .Replace("ACTION: Calculator[", "")
                    .Replace("]", "")
                    .Trim();

                var calc = new ToolsSkill().Calculator(expr);

                return Ok(new
                {
                    tool = "calculator",
                    expression = expr,
                    result = calc
                });
            }

            return Ok(new { response = output });
        }
    }

    public record AgentRequest(string Input);
}
