import { test, expect } from '@playwright/test';

/**
 * Generation Page E2E tests against the remote generator contract.
 *
 * Requests go to the mock API started by playwright.config.ts
 * (tests/e2e/mock-generator-api.mjs). Tokens drive behavior:
 *   test-token  -> success (fast)
 *   slow-token  -> success after 2.5s
 *   quota-token -> 429 daily limit
 *   anything else -> 401 invalid token
 */

const VALID_TOKEN = 'test-token';
const SLOW_TOKEN = 'slow-token';
const QUOTA_TOKEN = 'quota-token';

test.describe('Generation Page (remote API)', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/#/generate');
    await expect(page.getByTestId('access-token')).toBeVisible();
  });

  test('sends breed and seed to the remote API and renders the returned PNG', async ({ page }) => {
    let requestBody: { breed_index?: number; seed?: number | null } | null = null;
    let authHeader: string | null = null;
    await page.route('**/generate', async (route) => {
      authHeader = route.request().headers()['authorization'] ?? null;
      requestBody = route.request().postDataJSON();
      await route.continue();
    });

    const bengalIndex = 1; // Bengal, per the generated model contract

    await page.getByTestId('access-token').fill(VALID_TOKEN);
    await page.getByRole('combobox', { name: 'Cat Breed' }).click();
    await page.locator('[role="option"]:has-text("Bengal")').click();
    await page.getByTestId('noise-seed').fill('5150');
    await page.getByTestId('generate-button').click();

    const image = page.getByTestId('generated-image');
    await expect(image).toBeVisible({ timeout: 30_000 });
    await expect(image).toHaveAttribute('src', /^blob:/);
    await expect(image).toHaveAttribute('alt', /Bengal/);

    expect(requestBody).toEqual({ breed_index: bengalIndex, seed: 5150 });
    expect(authHeader).toBe(`Bearer ${VALID_TOKEN}`);
  });

  test('keeps the resolved seed reusable and downloads a PNG', async ({ page }) => {
    await page.getByTestId('access-token').fill(VALID_TOKEN);
    await page.getByTestId('generate-button').click();

    const image = page.getByTestId('generated-image');
    await expect(image).toBeVisible({ timeout: 30_000 });

    // Blank seed: the server chooses 7 and returns it via X-Seed.
    await expect(page.getByTestId('resolved-seed')).toContainText('Seed: 7');

    // Reuse copies the server-chosen seed back into the field.
    await page.getByTestId('reuse-seed').click();
    await expect(page.getByTestId('noise-seed')).toHaveValue('7');

    const downloadPromise = page.waitForEvent('download');
    await page.getByTestId('download-button').click();
    const download = await downloadPromise;
    expect(download.suggestedFilename()).toMatch(/^cat_.*\.png$/);
  });

  test('keeps the successful image identity after a later request fails', async ({ page }) => {
    await page.getByTestId('access-token').fill(VALID_TOKEN);
    await page.getByRole('combobox', { name: 'Cat Breed' }).click();
    await page.locator('[role="option"]:has-text("Bengal")').click();
    await page.getByTestId('noise-seed').fill('5150');
    await page.getByTestId('generate-button').click();

    const image = page.getByTestId('generated-image');
    await expect(image).toBeVisible({ timeout: 30_000 });
    const successfulSrc = await image.getAttribute('src');
    await expect(page.getByTestId('resolved-seed')).toContainText('Breed: Bengal');

    // Change the selection, then fail the next request (429 quota).
    await page.getByRole('combobox', { name: 'Cat Breed' }).click();
    await page.locator('[role="option"]:has-text("Birman")').click();
    await page.getByTestId('access-token').fill(QUOTA_TOKEN);
    await page.getByTestId('generate-button').click();
    await expect(page.getByText(/Daily generation limit reached/)).toBeVisible({
      timeout: 15_000,
    });

    // The existing result must still describe Bengal, not the new selection.
    await expect(image).toHaveAttribute('src', successfulSrc as string);
    await expect(image).toHaveAttribute('alt', /Bengal/);
    await expect(page.getByTestId('resolved-seed')).toContainText('Breed: Bengal');
    await expect(page.getByTestId('resolved-seed')).toContainText('Seed: 5150');

    const downloadPromise = page.waitForEvent('download');
    await page.getByTestId('download-button').click();
    expect((await downloadPromise).suggestedFilename()).toBe(
      'cat_bengal_seed_5150.png'
    );

    // A successful Birman request replaces the identity.
    await page.getByTestId('access-token').fill(VALID_TOKEN);
    await page.getByTestId('generate-button').click();
    await expect(page.getByTestId('resolved-seed')).toContainText('Breed: Birman', {
      timeout: 30_000,
    });
  });

  test('cancels a pending request and ignores its late result', async ({ page }) => {
    // A prior successful image must survive the cancelled request.
    await page.getByTestId('access-token').fill(VALID_TOKEN);
    await page.getByTestId('generate-button').click();
    const image = page.getByTestId('generated-image');
    await expect(image).toBeVisible({ timeout: 30_000 });
    const previousSrc = await image.getAttribute('src');
    const previousCaption = await page.getByTestId('resolved-seed').innerText();

    // A slow request, cancelled before the mock answers (2.5s delay).
    await page.getByTestId('access-token').fill(SLOW_TOKEN);
    await page.getByTestId('generate-button').click();
    await expect(page.getByTestId('cancel-button')).toBeVisible();
    await page.getByTestId('cancel-button').click();

    // Controls are usable again immediately.
    await expect(page.getByTestId('generate-button')).toBeEnabled();
    await expect(page.getByTestId('access-token')).toBeEnabled();
    await expect(page.getByTestId('breed-select')).toBeEnabled();
    await expect(page.getByTestId('cancel-button')).toHaveCount(0);
    await expect(page.getByText(/Generation cancelled/)).toHaveCount(0);

    // The prior image is preserved, and the late mock response never lands.
    await expect(image).toHaveAttribute('src', previousSrc as string);
    await expect(page.getByTestId('resolved-seed')).toHaveText(previousCaption);
    await page.waitForTimeout(3000);
    await expect(image).toHaveAttribute('src', previousSrc as string);

    // Another request still works after cancellation.
    await page.getByTestId('access-token').fill(VALID_TOKEN);
    await page.getByTestId('generate-button').click();
    await expect(page.getByTestId('generate-button')).toBeEnabled({ timeout: 30_000 });
  });

  test('disables controls while waiting for the remote generator', async ({ page }) => {
    await page.getByTestId('access-token').fill(SLOW_TOKEN);
    await page.getByTestId('generate-button').click();

    await expect(page.getByTestId('generate-button')).toBeDisabled();
    await expect(page.getByTestId('access-token')).toBeDisabled();
    await expect(page.getByTestId('breed-select')).toBeDisabled();
    await expect(page.getByTestId('noise-seed')).toBeDisabled();

    await expect(page.getByTestId('generated-image')).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId('generate-button')).toBeEnabled();
  });

  test('surfaces an invalid access token (401)', async ({ page }) => {
    await page.getByTestId('access-token').fill('wrong-token');
    await page.getByTestId('generate-button').click();

    await expect(page.getByText(/Invalid or missing access token/)).toBeVisible({
      timeout: 15_000,
    });
    await expect(page.getByTestId('generated-image')).toHaveCount(0);
    await expect(page.getByTestId('generate-button')).toBeEnabled();
  });

  test('surfaces the daily quota error (429)', async ({ page }) => {
    await page.getByTestId('access-token').fill(QUOTA_TOKEN);
    await page.getByTestId('generate-button').click();

    await expect(page.getByText(/Daily generation limit reached/)).toBeVisible({
      timeout: 15_000,
    });
    await expect(page.getByTestId('generated-image')).toHaveCount(0);
  });

  test('rejects a response without a seed header', async ({ page }) => {
    await page.route('**/generate', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'image/png',
        body: Buffer.from(
          'iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAYAAAAf8/9hAAAAFElEQVR42mP8z8BQz0AEYBxVSF+FAP2CB/90nZ0/AAAAAElFTkSuQmCC',
          'base64'
        ),
      });
    });

    await page.getByTestId('access-token').fill(VALID_TOKEN);
    await page.getByTestId('generate-button').click();

    await expect(page.getByText(/did not return a valid seed header/)).toBeVisible({
      timeout: 15_000,
    });
    await expect(page.getByTestId('generated-image')).toHaveCount(0);
  });

  test('rejects an out-of-range seed locally without calling the API', async ({ page }) => {
    let apiCalled = false;
    await page.route('**/generate', async (route) => {
      apiCalled = true;
      await route.continue();
    });

    await page.getByTestId('access-token').fill(VALID_TOKEN);
    await page.getByTestId('noise-seed').fill('4294967296');
    await page.getByTestId('generate-button').click();

    await expect(page.getByText(/non-negative integer/)).toBeVisible();
    await expect(page.getByTestId('generated-image')).toHaveCount(0);
    expect(apiCalled).toBe(false);
  });

  test('describes the fixed remote model configuration', async ({ page }) => {
    const caption = page.getByText(/Remote model: FLUX\.1-schnell/);
    await expect(caption).toBeVisible();
    await expect(caption).toContainText(/1024×1024/);
    await expect(caption).toContainText(/4 steps/);
  });
});
