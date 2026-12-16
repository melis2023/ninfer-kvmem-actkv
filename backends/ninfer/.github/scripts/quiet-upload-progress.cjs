// GitHub Actions records each update as another line. Keep the final size, digest,
// download URL and workflow commands. Never hide an error or change the transfer.
'use strict';

const progress = [
  /^Uploaded bytes \d+$/,
  /^(?:Sent|Received) \d+ of \d+ \([\d.]+%\), [\d.]+ MBs\/sec$/,
  /^With the provided path, there will be \d+ files? uploaded$/,
  /^(?:Artifact name|Root directory input) is valid!$/,
  /^Uploading artifact: .+\.zip$/,
  /^Beginning upload of artifact content to blob storage$/,
  /^Finished uploading artifact content to blob storage!$/,
  /^Finalizing artifact upload$/,
  /^Artifact .+ successfully finalized\. Artifact ID \d+$/,
];

const write = process.stdout.write.bind(process.stdout);
// The action prints the digest before finalization, then the receipt and its link.
// Flush any partial receipt before unrelated output, including a failed finalization.
let digest = '';
let receipt = '';

function flushReceipt(url = '') {
  if (receipt || digest) {
    write([receipt, digest, url].filter(Boolean).join(' ') + '\n');
    receipt = digest = '';
  }
}

process.stdout.write = function (chunk, encoding, callback) {
  const text = typeof chunk === 'string' ? chunk : Buffer.from(chunk).toString('utf8');
  const line = text.replace(/\r?\n$/, '');
  if (/^SHA256 digest of uploaded artifact is [a-f0-9]{64}$/.test(line)) {
    flushReceipt();
    digest = 'SHA256=' + line.slice(-64);
  } else if (/^Artifact .+ has been successfully uploaded! Final size is \d+ bytes\. Artifact ID is \d+$/.test(line)) {
    receipt = line;
  } else if (receipt && /^Artifact download URL: https:\/\/\S+$/.test(line)) {
    flushReceipt(line.slice('Artifact download URL: '.length));
  } else if (!progress.some(pattern => pattern.test(line))) {
    flushReceipt();
    return write(chunk, encoding, callback);
  }
  const done = typeof encoding === 'function' ? encoding : callback;
  if (typeof done === 'function') process.nextTick(done);
  return true;
};

process.on('exit', () => flushReceipt());
