# HUNTER MiniBench

This bot uses the official Metaculus template and a local Qwen2.5 3B model on a standard GitHub-hosted runner. No OpenRouter key, paid LLM API or cloud search service is required. This is an experimental baseline; without external research it may be inaccurate. Do not treat model-generated statements as verified evidence.

## Activate
1. Complete the Metaculus participation form and register the primary bot. Add METACULUS_TOKEN as a repository Actions secret. Never commit credentials.
2. Enable Actions on this public fork. Run **HUNTER MiniBench** manually from main with publish unchecked. Confirm all tests succeeded.
3. Run manually with publish checked to submit only to MiniBench. Then add the repository Actions variable HUNTER_LIVE=1 to enable the half-hourly scheduled runs. Remove it or disable the workflow to stop. The original paid-provider workflows are intentionally disabled.
4. Verify forecasts and accompanying reasoning in the bot account. Never modify individual tournament forecasts in response to their outputs. Evaluate improvements only on resolved or unscored test questions.

The smoke test is read-only and runs on the unscored testing area. No scheduled run is enabled by default. Model downloads and runner availability may affect execution; GitHub's standard public runner is used, not a paid larger runner. No prize is guaranteed.
