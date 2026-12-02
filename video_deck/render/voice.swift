// Cleans the voice track of a finished video. The picture is copied as is (no re-encode).
// usage: voice <in.mp4> <out.mp4>
// Chain: high-pass 85 Hz → Apple voice isolation (AUSoundIsolation, 90% wet; cuts room echo, hum and hiss)
//        → clarity EQ (−2.5 dB at 250 Hz, +3 dB at 3.2 kHz) → gentle compressor → loudness to a fixed speech level
//        → look-ahead peak limiter at −1 dBFS. The isolation adds ~62 ms of delay; it is measured and removed,
//        so lips and voice stay in sync.
import AVFoundation
import Accelerate

func cc(_ s: String) -> OSType { s.utf8.reduce(0) { ($0 << 8) | OSType($1) } }
func log(_ s: String) { FileHandle.standardError.write((s + "\n").data(using: .utf8)!) }
let args = CommandLine.arguments
let inURL = URL(fileURLWithPath: args[1]), outURL = URL(fileURLWithPath: args[2])
let SR = 48000.0
let mono = AVAudioFormat(standardFormatWithSampleRate: SR, channels: 1)!
let asset = AVURLAsset(url: inURL)
let vTrack = asset.tracks(withMediaType: .video)[0], aTrack = asset.tracks(withMediaType: .audio)[0]

// ---- 1. decode the audio to mono float
var x: [Float] = []
do {
  let r = try! AVAssetReader(asset: asset)
  let o = AVAssetReaderTrackOutput(track: aTrack, outputSettings: [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: SR, AVNumberOfChannelsKey: 1,
    AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false])
  r.add(o); r.startReading()
  while let sb = o.copyNextSampleBuffer() {
    let bb = CMSampleBufferGetDataBuffer(sb)!; let n = CMBlockBufferGetDataLength(bb) / 4
    var tmp = [Float](repeating: 0, count: n)
    tmp.withUnsafeMutableBytes { _ = CMBlockBufferCopyDataBytes(bb, atOffset: 0, dataLength: n * 4, destination: $0.baseAddress!) }
    x += tmp
  }
}
log(String(format: "audio in: %.2f s", Double(x.count) / SR))

func frameDb(_ v: [Float], _ ms: Double = 50) -> [Float] {
  let n = Int(SR * ms / 1000)
  return stride(from: 0, to: v.count - n, by: n).map { i in var r: Float = 0; v.withUnsafeBufferPointer { vDSP_rmsqv($0.baseAddress! + i, 1, &r, vDSP_Length(n)) }; return 20 * log10(max(r, 1e-9)) }
}
func pct(_ v: [Float], _ p: Double) -> Float { let s = v.sorted(); return s[min(s.count - 1, Int(Double(s.count) * p))] }
func levels(_ name: String, _ v: [Float]) { let f = frameDb(v); log(String(format: "%@ noise floor %.1f dB, speech %.1f dB, peak %.1f dB", name, pct(f, 0.1), pct(f, 0.9), 20 * log10(v.map(abs).max()!))) }
levels("before:", x)

// ---- 2. offline chain
let engine = AVAudioEngine()
try! engine.enableManualRenderingMode(.offline, format: mono, maximumFrameCount: 4096)
let player = AVAudioPlayerNode()
let hp = AVAudioUnitEQ(numberOfBands: 1)
hp.bands[0].filterType = .highPass; hp.bands[0].frequency = 85; hp.bands[0].bypass = false
let sem = DispatchSemaphore(value: 0); var iso: AVAudioUnit!, dyn: AVAudioUnit!
func au(_ st: String) -> AVAudioUnit { var u: AVAudioUnit!; AVAudioUnit.instantiate(with: AudioComponentDescription(componentType: kAudioUnitType_Effect, componentSubType: cc(st), componentManufacturer: kAudioUnitManufacturer_Apple, componentFlags: 0, componentFlagsMask: 0), options: []) { v, _ in u = v; sem.signal() }; sem.wait(); return u }
iso = au("vois"); dyn = au("dcmp")
iso.auAudioUnit.parameterTree!.parameter(withAddress: 0)!.value = 90          // wet/dry %
let eq = AVAudioUnitEQ(numberOfBands: 3)
eq.bands[0].filterType = .parametric; eq.bands[0].frequency = 250; eq.bands[0].bandwidth = 1.2; eq.bands[0].gain = -2.5; eq.bands[0].bypass = false
eq.bands[1].filterType = .parametric; eq.bands[1].frequency = 3200; eq.bands[1].bandwidth = 1.5; eq.bands[1].gain = 3; eq.bands[1].bypass = false
eq.bands[2].filterType = .lowPass; eq.bands[2].frequency = 15000; eq.bands[2].bypass = false
let dp = dyn.auAudioUnit.parameterTree!
for (k, v) in [(0, -26.0), (1, 8.0), (4, 0.008), (5, 0.18), (6, 0.0)] as [(UInt64, Float)] { dp.parameter(withAddress: k)!.value = v }
for n in [player, hp, iso!, eq, dyn!] as [AVAudioNode] { engine.attach(n) }
engine.connect(player, to: hp, format: mono); engine.connect(hp, to: iso, format: mono); engine.connect(iso, to: eq, format: mono)
engine.connect(eq, to: dyn, format: mono); engine.connect(dyn, to: engine.mainMixerNode, format: mono)
let inBuf = AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: AVAudioFrameCount(x.count))!; inBuf.frameLength = inBuf.frameCapacity
x.withUnsafeBufferPointer { inBuf.floatChannelData![0].update(from: $0.baseAddress!, count: x.count) }
try! engine.start(); player.scheduleBuffer(inBuf); player.play()
var y = [Float](); y.reserveCapacity(x.count + 48000)
let ob = AVAudioPCMBuffer(pcmFormat: engine.manualRenderingFormat, frameCapacity: 4096)!
while y.count < x.count + 48000 {
  guard (try? engine.renderOffline(4096, to: ob)) == .success else { break }
  y += UnsafeBufferPointer(start: ob.floatChannelData![0], count: Int(ob.frameLength))
}
engine.stop()
let bad = y.filter { !$0.isFinite }.count
log("rendered \(y.count) samples, non-finite: \(bad), max \(y.filter { $0.isFinite }.map(abs).max() ?? 0)")

// ---- 3. measure and remove the chain's delay (cross-correlation over the first 60 s)
func bestLag(_ lo: Int, _ hi: Int, step: Int, stride st: Int) -> Int {
  let N = min(x.count, Int(SR * 60)); var best = (lo, -Float.infinity)
  for lag in Swift.stride(from: lo, through: hi, by: step) {
    var s: Float = 0; var i = 0
    while i < N && i + lag < y.count { s += x[i] * y[i + lag]; i += st }
    if s > best.1 { best = (lag, s) }
  }
  return best.0
}
let coarse = bestLag(0, 9600, step: 48, stride: 5)
let lag = bestLag(max(0, coarse - 96), coarse + 96, step: 1, stride: 3)
log(String(format: "delay removed: %d samples (%.2f ms)", lag, Double(lag) / 48))
y = Array(y[lag..<(lag + x.count)])

// ---- 4. loudness: put the speech level (90th percentile of 50 ms frames) at −17 dBFS
let target: Float = -17
let g = pow(10, (target - pct(frameDb(y), 0.9)) / 20)
vDSP_vsmul(y, 1, [g], &y, 1, vDSP_Length(y.count))

// ---- 5. look-ahead peak limiter, ceiling −1 dBFS (5 ms look-ahead, smooth gain, 80 ms release)
do {
  let ceil = Float(pow(10, -1.0 / 20)), L = 240, n = y.count
  var graw = [Float](repeating: 1, count: n)
  for i in 0..<n { let a = abs(y[i]); if a > ceil { graw[i] = ceil / a } }
  var gmin = [Float](repeating: 1, count: n)              // sliding minimum over ±L (monotonic deque)
  var dq: [Int] = []; var head = 0
  for i in 0..<(n + L) {
    if i < n { while dq.count > head && graw[dq.last!] >= graw[i] { dq.removeLast() }; dq.append(i) }
    let c = i - L
    if c >= 0 { while dq[head] < c - L { head += 1 }; gmin[c] = graw[dq[head]] }
  }
  var gs = [Float](repeating: 1, count: n)                 // moving average over ±L of the minimum: never above graw
  let w = Float(2 * L + 1); var acc: Float = w   // window starts full of 1s (no reduction before the start)
  for i in 0..<(n + L) {
    if i < n { acc += gmin[i] } else { acc += 1 }
    if i - 2 * L - 1 >= 0 { acc -= gmin[i - 2 * L - 1] } else { acc -= 1 }
    let c = i - L; if c >= 0 { gs[c] = acc / w }
  }
  let rel = Float(1 - exp(-1 / (0.08 * SR))); var cur: Float = 1; var hits = 0
  for i in 0..<n { cur = gs[i] < cur ? gs[i] : cur + (gs[i] - cur) * rel; if cur < 0.999 { hits += 1 }; y[i] *= cur }
  log(String(format: "limiter active on %.2f%% of samples", 100 * Double(hits) / Double(n)))
}
levels("after: ", y)

// ---- 6. write: video copied as is, cleaned audio as AAC (stereo, 192 kbps)
try? FileManager.default.removeItem(at: outURL)
let writer = try! AVAssetWriter(outputURL: outURL, fileType: .mp4)
let vin = AVAssetWriterInput(mediaType: .video, outputSettings: nil, sourceFormatHint: (vTrack.formatDescriptions[0] as! CMFormatDescription))
vin.expectsMediaDataInRealTime = false; vin.transform = vTrack.preferredTransform
let ain = AVAssetWriterInput(mediaType: .audio, outputSettings: [AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: SR, AVNumberOfChannelsKey: 2, AVEncoderBitRateKey: 192_000])
ain.expectsMediaDataInRealTime = false
writer.add(vin); writer.add(ain)
let vr = try! AVAssetReader(asset: asset)
let vout = AVAssetReaderTrackOutput(track: vTrack, outputSettings: nil); vout.alwaysCopiesSampleData = false
vr.add(vout); vr.startReading()
writer.startWriting(); writer.startSession(atSourceTime: .zero)
var asbd = AudioStreamBasicDescription(mSampleRate: SR, mFormatID: kAudioFormatLinearPCM, mFormatFlags: kLinearPCMFormatFlagIsSignedInteger | kLinearPCMFormatFlagIsPacked,
  mBytesPerPacket: 4, mFramesPerPacket: 1, mBytesPerFrame: 4, mChannelsPerFrame: 2, mBitsPerChannel: 16, mReserved: 0)
var afd: CMAudioFormatDescription?; CMAudioFormatDescriptionCreate(allocator: nil, asbd: &asbd, layoutSize: 0, layout: nil, magicCookieSize: 0, magicCookie: nil, extensions: nil, formatDescriptionOut: &afd)
var aPos = 0; let chunk = 4800; var vDone = false, aDone = false
func nextAudio() -> CMSampleBuffer? {
  guard aPos < y.count else { return nil }
  let n = min(chunk, y.count - aPos)
  var d = [Int16](repeating: 0, count: n * 2)
  for i in 0..<n { let v = Int16(max(-32767, min(32767, y[aPos + i] * 32767))); d[2 * i] = v; d[2 * i + 1] = v }
  var bb: CMBlockBuffer?
  CMBlockBufferCreateWithMemoryBlock(allocator: nil, memoryBlock: nil, blockLength: n * 4, blockAllocator: nil, customBlockSource: nil, offsetToData: 0, dataLength: n * 4, flags: kCMBlockBufferAssureMemoryNowFlag, blockBufferOut: &bb)
  d.withUnsafeBytes { _ = CMBlockBufferReplaceDataBytes(with: $0.baseAddress!, blockBuffer: bb!, offsetIntoDestination: 0, dataLength: n * 4) }
  var sb: CMSampleBuffer?
  CMAudioSampleBufferCreateReadyWithPacketDescriptions(allocator: nil, dataBuffer: bb!, formatDescription: afd!, sampleCount: n, presentationTimeStamp: CMTime(value: CMTimeValue(aPos), timescale: 48000), packetDescriptions: nil, sampleBufferOut: &sb)
  aPos += n; return sb
}
var pendV: CMSampleBuffer? = vout.copyNextSampleBuffer(); var stall = 0
while !(vDone && aDone) {
  var progressed = false
  // feed whichever input the writer is ready for; audio may run up to 3 s ahead of the picture
  let vt = pendV.map { CMSampleBufferGetPresentationTimeStamp($0).seconds } ?? .infinity
  let at = Double(aPos) / SR
  if !vDone && vin.isReadyForMoreMediaData {
    if let s = pendV { vin.append(s); pendV = vout.copyNextSampleBuffer(); progressed = true } else { vin.markAsFinished(); vDone = true; progressed = true }
  }
  if !aDone && ain.isReadyForMoreMediaData && (vDone || at <= vt + 3) {
    if let s = nextAudio() { ain.append(s); progressed = true } else { ain.markAsFinished(); aDone = true; progressed = true }
  }
  if !progressed {
    usleep(1000); stall += 1
    if stall % 3000 == 0 { log("stalled: vDone \(vDone) aDone \(aDone) vReady \(vin.isReadyForMoreMediaData) aReady \(ain.isReadyForMoreMediaData) vt \(vt) at \(at) status \(writer.status.rawValue) \(writer.error?.localizedDescription ?? "")") }
    if writer.status == .failed { log("writer failed: \(String(describing: writer.error))"); exit(1) }
  } else { stall = 0 }
}
let fin = DispatchSemaphore(value: 0); writer.finishWriting { fin.signal() }; fin.wait()
print("wrote \(outURL.path), status \(writer.status.rawValue) \(writer.error?.localizedDescription ?? "")")
