// SPDX-License-Identifier: Apache-2.0
// Negotiate optional features with both the worker and the example server.
export function features({ realtime = {}, example = {} } = {}) {
  const agent = example.agent === true && realtime.fc_duplex === true &&
    realtime.tool_execution === 'client' && realtime.tool_format === 'minicpm4_xml';
  return {
    voice: realtime.audio_output === 'f32le-24000',
    video: realtime.video_frames > 0,
    captions: realtime.transcription === true,
    agent, web: agent && example.web === true,
  };
}

export function sessionOptions(options, language) {
  // Both conversation modes must omit extensions that the worker did not
  // advertise. Older workers reject unknown fields even when set to "off".
  const xe = { version: 1 };
  if (options.captions) xe.transcription = language;
  return { generate_audio: options.voice, xe };
}

export function conversation(options, language) {
  return {
    ...sessionOptions(options, language), fc_duplex: false,
    system_prompt: 'Streaming Omni Conversation. Always reply in English. ' +
      'Keep your answers brief and conversational. You have no live web or weather access.',
  };
}
