using Microsoft.AspNetCore.Builder;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.SemanticKernel;
using MLNetRegressionAPI.Services;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddSingleton<PredictionService>();
// ✅ Add services to the container
builder.Services.AddControllers();

// ✅ Enable Swagger
builder.Services.AddEndpointsApiExplorer();
builder.Services.AddSwaggerGen();

// ✅ Allow CORS (for Angular/Postman)
builder.Services.AddCors(options =>
{
    options.AddPolicy("AllowAll", policy =>
        policy.AllowAnyOrigin()
              .AllowAnyMethod()
              .AllowAnyHeader());
});

// ✅ Add ML service
builder.Services.AddSingleton<IrisMLService>();
builder.Services.AddSingleton<RegressionMLService>();
builder.Services.AddSingleton<AdvancedRegressionMLService>();

// Add Semantic Kernel
var kernelBuilder = Kernel.CreateBuilder();

// OpenAI Chat Completion
kernelBuilder.AddOpenAIChatCompletion(
    modelId: "gpt-4o-mini",
    apiKey: Environment.GetEnvironmentVariable("OPENAI_API_KEY")
);

// Register Tools Plugin
kernelBuilder.Plugins.AddFromType<ToolsSkill>("tools");

// Build Kernel
var kernel = kernelBuilder.Build();
builder.Services.AddSingleton(kernel);


var app = builder.Build();

// ✅ Configure middleware
if (app.Environment.IsDevelopment())
{
    app.UseSwagger();
    app.UseSwaggerUI();
}

// ✅ Use static files (optional)
app.UseStaticFiles();

// ✅ Enable CORS
app.UseCors("AllowAll");

// ✅ Routing
app.UseRouting();
app.UseAuthorization();

// ✅ Map controllers
app.MapControllers();

// ✅ Run the app
app.Run();

app.MapGet("/", () => "ML.NET Regression API is running");

app.MapGet("/predict", (float size, PredictionService predictor) =>
{
    var price = predictor.Predict(size);
    return Results.Ok(new { Size = size, PredictedPrice = price });
});

app.Run();
