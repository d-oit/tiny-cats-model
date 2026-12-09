import { useEffect, useState } from "react";

import { MAX_GENERATOR_SEED } from "../../api/generatorApi";
import { CAT_BREEDS } from "../../constants";
import {
  GENERATOR_API_UNCONFIGURED_MESSAGE,
  useGeneration,
} from "../../hooks/useGeneration";

import AutoFixHighIcon from "@mui/icons-material/AutoFixHigh";
import DownloadIcon from "@mui/icons-material/Download";
import RefreshIcon from "@mui/icons-material/Refresh";
import ReplayIcon from "@mui/icons-material/Replay";
import {
  Alert,
  Box,
  Button,
  Card,
  CardMedia,
  FormControl,
  Grid,
  InputLabel,
  LinearProgress,
  MenuItem,
  Paper,
  Select,
  TextField,
  Typography,
} from "@mui/material";

export default function GeneratePage() {
  const { apiUrl, status, generate } = useGeneration();
  const configured = Boolean(apiUrl);
  const isGenerating = status.kind === "generating";
  const coldStart = status.kind === "generating" && status.coldStart;

  const [accessToken, setAccessToken] = useState("");
  const [breedIndex, setBreedIndex] = useState<number>(0);
  const [seedInput, setSeedInput] = useState("");
  const [inputError, setInputError] = useState<string | null>(null);

  const [generatedImage, setGeneratedImage] = useState<string | null>(null);
  const [lastSeed, setLastSeed] = useState<number | null>(null);
  const [generationSeconds, setGenerationSeconds] = useState<number | null>(null);

  useEffect(() => {
    if (!generatedImage) return;
    return () => URL.revokeObjectURL(generatedImage);
  }, [generatedImage]);

  const parsedSeed = (): number | null => {
    if (seedInput.trim() === "") return null;
    const value = Number(seedInput);
    if (!Number.isInteger(value) || value < 0 || value > MAX_GENERATOR_SEED) {
      throw new Error(
        `Noise seed must be a non-negative integer up to ${MAX_GENERATOR_SEED} (or blank for server-chosen).`
      );
    }
    return value;
  };

  const handleGenerate = async () => {
    if (isGenerating || !configured) return;

    let seed: number | null;
    try {
      seed = parsedSeed();
    } catch (err) {
      setInputError(err instanceof Error ? err.message : "Invalid seed");
      return;
    }
    setInputError(null);

    try {
      const result = await generate({ breedIndex, seed }, accessToken);
      if (generatedImage) URL.revokeObjectURL(generatedImage);
      setGeneratedImage(URL.createObjectURL(result.image));
      setLastSeed(result.seed);
      setGenerationSeconds(result.generationSeconds);
    } catch {
      // API errors are surfaced through `status`; keep the previous image.
    }
  };

  const handleRandomizeSeed = () => {
    setSeedInput(String(Math.floor(Math.random() * (MAX_GENERATOR_SEED + 1))));
  };

  const handleReuseSeed = () => {
    if (lastSeed !== null) setSeedInput(String(lastSeed));
  };

  const breedName = CAT_BREEDS.find((b) => b.index === breedIndex)?.name || "Other";

  const handleDownload = () => {
    if (!generatedImage) return;
    const stem = breedName.toLowerCase().replace(/\s+/g, "_");
    const link = document.createElement("a");
    link.href = generatedImage;
    link.download = `cat_${stem}_seed_${lastSeed ?? "random"}.png`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const errorMessage = inputError ?? (status.kind === "error" ? status.error.message : null);

  return (
    <>
      <div className="column container">
        <Typography variant="h3" fontWeight="400" sx={{ mt: 1, mb: 2, letterSpacing: "-0.02em" }}>
          Cat Image Generator
        </Typography>
        <Typography
          variant="body1"
          component="div"
          sx={{
            fontSize: "1.125rem",
            lineHeight: 1.75,
            textAlign: "left",
            paddingLeft: "1em",
            paddingRight: "1em",
            maxWidth: "1100px",
          }}
        >
          Generate cat images with the remote FLUX.1-schnell model (1024×1024, 4 steps,
          guidance scale 0) hosted on Modal. No local model is downloaded; generation happens
          on a remote GPU.
        </Typography>
        {!configured && (
          <Alert severity="error" sx={{ mt: 2, maxWidth: 900 }} data-testid="api-unconfigured-alert">
            {GENERATOR_API_UNCONFIGURED_MESSAGE} No local fallback is available.
          </Alert>
        )}
        {coldStart && (
          <Alert severity="info" sx={{ mt: 2, maxWidth: 900 }}>
            Cold start: the remote GPU may still be waking up, so this first generation can
            take noticeably longer.
          </Alert>
        )}
      </div>

      <div className="row container" style={{ justifyContent: "center", gap: "2rem" }}>
        {/* Control Panel */}
        <Paper
          elevation={3}
          sx={{
            p: 3,
            display: "flex",
            flexDirection: "column",
            minWidth: 350,
            maxWidth: 450,
          }}
        >
          <Typography variant="h6" gutterBottom>
            Generation Settings
          </Typography>

          <TextField
            label="Access token"
            type="password"
            value={accessToken}
            onChange={(event) => setAccessToken(event.target.value)}
            disabled={!configured || isGenerating}
            autoComplete="off"
            size="small"
            fullWidth
            sx={{ mb: 2 }}
            inputProps={{ "data-testid": "access-token" }}
            helperText="Required. A private server token held only in memory, never stored."
          />

          <FormControl fullWidth sx={{ mb: 2 }}>
            <InputLabel id="breed-select-label">Cat Breed</InputLabel>
            <Select
              labelId="breed-select-label"
              value={breedIndex}
              label="Cat Breed"
              onChange={(e) => setBreedIndex(Number(e.target.value))}
              disabled={!configured || isGenerating}
              inputProps={{ "data-testid": "breed-select" }}
            >
              {CAT_BREEDS.map((breed) => (
                <MenuItem key={breed.index} value={breed.index}>
                  {breed.name}
                </MenuItem>
              ))}
            </Select>
          </FormControl>

          <TextField
            label="Seed (blank = server-chosen)"
            type="number"
            value={seedInput}
            onChange={(event) => setSeedInput(event.target.value)}
            disabled={!configured || isGenerating}
            inputProps={{
              min: 0,
              max: MAX_GENERATOR_SEED,
              step: 1,
              "data-testid": "noise-seed",
            }}
            size="small"
            fullWidth
            sx={{ mb: 2 }}
            helperText={`Deterministic 32-bit seed 0–${MAX_GENERATOR_SEED}; blank lets the server choose.`}
          />

          <Typography variant="caption" color="text.secondary" display="block" sx={{ mb: 2 }}>
            Remote model: FLUX.1-schnell · 1024×1024 · 4 steps · guidance scale fixed at 0
          </Typography>

          <Button
            variant="contained"
            size="large"
            startIcon={<AutoFixHighIcon />}
            onClick={handleGenerate}
            disabled={!configured || isGenerating}
            fullWidth
            sx={{ mb: 2 }}
            data-testid="generate-button"
          >
            {isGenerating ? "Generating…" : "Generate"}
          </Button>

          <Grid container spacing={2}>
            <Grid size={{ xs: 6 }}>
              <Button
                variant="outlined"
                startIcon={<RefreshIcon />}
                onClick={handleRandomizeSeed}
                disabled={!configured || isGenerating}
                fullWidth
              >
                Randomize Seed
              </Button>
            </Grid>
            <Grid size={{ xs: 6 }}>
              <Button
                variant="outlined"
                startIcon={<ReplayIcon />}
                onClick={handleReuseSeed}
                disabled={!configured || isGenerating || lastSeed === null}
                fullWidth
                data-testid="reuse-seed"
              >
                Reuse Seed
              </Button>
            </Grid>
          </Grid>

          <Button
            variant="outlined"
            startIcon={<DownloadIcon />}
            onClick={handleDownload}
            disabled={!generatedImage}
            fullWidth
            sx={{ mt: 2 }}
            data-testid="download-button"
          >
            Download
          </Button>

          {errorMessage && (
            <Alert severity="error" sx={{ mt: 2 }} role="alert">
              {errorMessage}
            </Alert>
          )}
        </Paper>

        {/* Generated Image */}
        <Paper
          elevation={3}
          sx={{
            p: 3,
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            minWidth: 400,
            minHeight: 450,
          }}
        >
          <Typography variant="h6" gutterBottom>
            Generated Image
          </Typography>

          <Card
            sx={{
              width: 256,
              height: 256,
              mt: 2,
              mb: 2,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              backgroundColor: "grey.100",
              border: generatedImage ? "none" : "2px dashed",
              borderColor: "grey.400",
            }}
          >
            {generatedImage ? (
              <CardMedia
                component="img"
                image={generatedImage}
                alt={`Generated ${breedName} cat`}
                sx={{ width: 256, height: 256, objectFit: "cover" }}
                data-testid="generated-image"
              />
            ) : (
              <Typography variant="body2" color="text.secondary" align="center">
                {isGenerating ? "Waiting for the remote generator…" : "Click Generate to create an image"}
              </Typography>
            )}
          </Card>

          {isGenerating && (
            <Box aria-live="polite" sx={{ width: "100%" }} data-testid="generation-progress">
              <LinearProgress />
              <Typography variant="caption" color="text.secondary" sx={{ display: "block", mt: 1 }}>
                {coldStart
                  ? "Cold start: the remote GPU may still be waking up, so this first generation can take longer."
                  : "Generating on the remote GPU…"}
              </Typography>
            </Box>
          )}

          {generatedImage && (
            <Typography
              variant="caption"
              color="text.secondary"
              sx={{ mb: 1, textAlign: "center" }}
              data-testid="resolved-seed"
            >
              Breed: {breedName} · Seed: {lastSeed ?? "unknown"} · Server time:{" "}
              {generationSeconds?.toFixed(2)}s
            </Typography>
          )}
        </Paper>
      </div>
    </>
  );
}
