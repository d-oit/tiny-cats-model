import { useEffect, useRef, useState } from "react";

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
  const { apiUrl, status, generate, cancel } = useGeneration();
  const configured = Boolean(apiUrl);
  const isGenerating = status.kind === "generating";
  const coldStart = status.kind === "generating" && status.coldStart;

  // Each request gets an id: a cancelled request can still resolve later, and
  // its result must never overwrite the image shown after cancellation.
  const requestIdRef = useRef(0);

  const [accessToken, setAccessToken] = useState("");
  const [breedIndex, setBreedIndex] = useState<number>(0);
  const [seedInput, setSeedInput] = useState("");
  const [inputError, setInputError] = useState<string | null>(null);

  // One record per successful generation: the image, the breed it was
  // requested for, the resolved seed and the server time. They must always
  // change together, or a failed request would relabel the previous image
  // with the currently selected breed.
  const [result, setResult] = useState<{
    image: string;
    breedName: string;
    seed: number | null;
    seconds: number | null;
  } | null>(null);

  useEffect(() => {
    if (!result) return;
    return () => URL.revokeObjectURL(result.image);
  }, [result]);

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

    const requestedBreed =
      CAT_BREEDS.find((breed) => breed.index === breedIndex)?.name || "Other";
    const requestId = ++requestIdRef.current;
    try {
      const response = await generate({ breedIndex, seed }, accessToken);
      if (requestId !== requestIdRef.current) {
        // Cancelled or superseded while in flight: drop the late result
        // without creating an object URL nobody would revoke.
        return;
      }
      // Replacing the record revokes the previous object URL via the effect.
      setResult({
        image: URL.createObjectURL(response.image),
        breedName: requestedBreed,
        seed: response.seed,
        seconds: response.generationSeconds,
      });
    } catch {
      // API errors are surfaced through `status`; the previous result (and
      // its breed, seed and filename) is deliberately kept unchanged.
    }
  };

  const handleCancel = () => {
    requestIdRef.current += 1;
    cancel();
  };

  const handleRandomizeSeed = () => {
    setSeedInput(String(Math.floor(Math.random() * (MAX_GENERATOR_SEED + 1))));
  };

  const handleReuseSeed = () => {
    if (result?.seed != null) setSeedInput(String(result.seed));
  };

  const handleDownload = () => {
    if (!result) return;
    const stem = result.breedName.toLowerCase().replace(/\s+/g, "_");
    const link = document.createElement("a");
    link.href = result.image;
    link.download = `cat_${stem}_seed_${result.seed ?? "random"}.png`;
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

          {isGenerating && (
            <Button
              variant="outlined"
              color="warning"
              onClick={handleCancel}
              fullWidth
              sx={{ mb: 2 }}
              data-testid="cancel-button"
            >
              Cancel
            </Button>
          )}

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
                disabled={!configured || isGenerating || result?.seed == null}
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
            disabled={!result}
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
              border: result ? "none" : "2px dashed",
              borderColor: "grey.400",
            }}
          >
            {result ? (
              <CardMedia
                component="img"
                image={result.image}
                alt={`Generated ${result.breedName} cat`}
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

          {result && (
            <Typography
              variant="caption"
              color="text.secondary"
              sx={{ mb: 1, textAlign: "center" }}
              data-testid="resolved-seed"
            >
              Breed: {result.breedName} · Seed: {result.seed ?? "unknown"} · Server time:{" "}
              {result.seconds?.toFixed(2)}s
            </Typography>
          )}
        </Paper>
      </div>
    </>
  );
}
