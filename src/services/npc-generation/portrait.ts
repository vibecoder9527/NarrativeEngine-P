import type { EndpointConfig } from '../../types';
import { llmFetch } from '../llm/llmFetch';
import {
    isOpenRouterImageProvider,
    openRouterImagesUrl,
    buildOpenRouterImageBody,
    extractOpenRouterImage,
} from '../../utils/openRouterImage';

// ============================================================================
// Image Generation API
// ============================================================================

// Matches the scene-image negative list (server/services/imageProvider.js) — the portrait
// path used to carry a much shorter one, which let name captions and seal stamps through.
// OpenRouter has no negative_prompt field, so buildPortraitPrompt() states the same rule
// in the positive prompt; both are needed.
const PORTRAIT_NEGATIVE = 'multiple people, group, crowd, split screen, twins, double, text, words, writing, letters, font, typography, calligraphy, handwriting, captions, subtitles, nameplate, seal stamp, watermark, logo, signature';

/** Returns either a hosted image URL or a `data:` URI — both are accepted by
 *  downloadImageToLocal(), which hands the value to the server to fetch and store. */
export async function generateNPCPortrait(config: EndpointConfig, prompt: string): Promise<string> {
    if (!config.endpoint) {
        throw new Error('Image AI not configured');
    }

    const openRouter = isOpenRouterImageProvider(config);

    if (openRouter && !config.modelName) {
        throw new Error('OpenRouter requires an image model name (e.g. google/gemini-2.5-flash-image) in the provider settings.');
    }

    // OpenRouter's native image API vs. the OpenAI-compatible /images/generations shape.
    const payload = openRouter
        ? buildOpenRouterImageBody(config.modelName, prompt, '3:4', '3:4')
        : {
            model: config.modelName || 'nano-banana',
            prompt,
            negative_prompt: PORTRAIT_NEGATIVE,
            size: '896x1152',
            response_format: 'url',
        };

    const headers: Record<string, string> = {
        'Content-Type': 'application/json',
    };
    if (config.apiKey) {
        headers['Authorization'] = `Bearer ${config.apiKey}`;
    }

    // Normalize: strip trailing slashes and any pre-existing /images/generations suffix,
    // then always append the correct path. Works for both base endpoints and full paths.
    const baseEndpoint = config.endpoint
        .replace(/\/+$/, '')                   // strip trailing slashes
        .replace(/\/images\/generations$/, ''); // strip suffix if already present
    const url = openRouter ? openRouterImagesUrl(config.endpoint) : `${baseEndpoint}/images/generations`;

    try {
        console.log('[Image Engine] Sending payload:', payload);
        const res = await llmFetch(url, {
            method: 'POST',
            headers,
            body: JSON.stringify(payload),
        });

        if (!res.ok) {
            const err = await res.text();
            throw new Error(`Failed to generate image: ${err}`);
        }

        const data = await res.json();

        if (openRouter) {
            // OpenRouter answers with base64 bytes, not a URL.
            const image = extractOpenRouterImage(data);
            if (image) return image;
            throw new Error('Unexpected output format from OpenRouter: ' + JSON.stringify(data));
        }

        // OpenAI Images API: `url` (nano-gpt, hosted) or `b64_json` (local
        // ComfyUI / OpenAI-compatible proxies that never host a file).
        const item = data?.data?.[0];
        if (item?.url) return item.url;
        if (typeof item?.b64_json === 'string' && item.b64_json.length > 0) {
            return `data:${item.media_type || 'image/png'};base64,${item.b64_json}`;
        }

        throw new Error('Unexpected output format from Image AI: ' + JSON.stringify(data));
    } catch (error) {
        console.error('[Image Engine] Error generating portrait:', error);
        throw error;
    }
}
