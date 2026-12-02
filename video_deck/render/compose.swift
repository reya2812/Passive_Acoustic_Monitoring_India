// Reads length-prefixed JPEG frames (the animation) from stdin, puts the speaker recordings into the
// face-cam box, joins their audio and writes an H.264 + AAC MP4.
// usage: compose <out.mp4> <fps> <t0> <clips.json>
import Foundation
import AVFoundation
import CoreImage
import ImageIO

struct Cfg: Decodable { let clips: [String]; let box: [Double]; let radius: Double; let cropTop: Double; let fadeOut: Double; let gainDb: [Double]?
  let tags: [String]?; let tagPad: Double?; let tagInset: Double? }   // name tags: one PNG per clip (made by tags.mjs), paths relative to clips.json
let args = CommandLine.arguments
let outURL = URL(fileURLWithPath: args[1]); let fps = Int32(args[2])!; let T0 = Double(args[3])!
let cfgURL = URL(fileURLWithPath: args[4])
let cfg = try! JSONDecoder().decode(Cfg.self, from: Data(contentsOf: cfgURL))
let W = 1920, H = 1080
let bx = cfg.box[0], by = Double(H) - cfg.box[1] - cfg.box[3], bw = cfg.box[2], bh = cfg.box[3]   // CI coords: origin bottom-left
// name tags sit inside the camera box, bottom-left, tagInset px from its edges
let tagImgs: [CIImage] = (cfg.tags ?? []).map { p in
  let im = CIImage(contentsOf: cfgURL.deletingLastPathComponent().appendingPathComponent(p))!
  let d = (cfg.tagInset ?? 12) - (cfg.tagPad ?? 0)
  return im.transformed(by: CGAffineTransform(translationX: bx + d, y: by + d))
}

// ---- one composition with the five recordings back to back
let comp = AVMutableComposition()
let cv = comp.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid)!
let ca = comp.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid)!
var cursor = CMTime.zero
var starts: [Double] = []
for p in cfg.clips {
  starts.append(cursor.seconds)
  let a = AVURLAsset(url: p.hasPrefix("/") ? URL(fileURLWithPath: p) : cfgURL.deletingLastPathComponent().appendingPathComponent(p))   // relative paths: from clips.json's folder
  let vt = a.tracks(withMediaType: .video)[0], at = a.tracks(withMediaType: .audio)[0]
  try! cv.insertTimeRange(vt.timeRange, of: vt, at: cursor + vt.timeRange.start)
  try! ca.insertTimeRange(at.timeRange, of: at, at: cursor + at.timeRange.start)
  FileHandle.standardError.write("clip \(p.split(separator: "/").last!) at \(String(format: "%.3f", cursor.seconds))\n".data(using: .utf8)!)
  cursor = cursor + a.duration
}
let total = cursor.seconds
let startT = CMTime(seconds: T0, preferredTimescale: 600)

let vreader = try! AVAssetReader(asset: comp)
vreader.timeRange = CMTimeRange(start: startT, end: comp.duration)
let vout = AVAssetReaderTrackOutput(track: cv, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
vout.alwaysCopiesSampleData = false
vreader.add(vout); vreader.startReading()

// ---- writer
try? FileManager.default.removeItem(at: outURL)
let writer = try! AVAssetWriter(outputURL: outURL, fileType: .mp4)
let vin = AVAssetWriterInput(mediaType: .video, outputSettings: [
  AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: W, AVVideoHeightKey: H,
  AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 12_000_000, AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel]])
vin.expectsMediaDataInRealTime = false
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: vin, sourcePixelBufferAttributes: [
  kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey as String: W, kCVPixelBufferHeightKey as String: H])
writer.add(vin)
let ain = AVAssetWriterInput(mediaType: .audio, outputSettings: [AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: 48000, AVNumberOfChannelsKey: 2, AVEncoderBitRateKey: 192_000])
ain.expectsMediaDataInRealTime = false
writer.add(ain)
writer.startWriting(); writer.startSession(atSourceTime: .zero)

// ---- static layers: rounded mask, soft shadow, hairline border
func cgLayer(_ draw: (CGContext) -> Void) -> CIImage {
  let ctx = CGContext(data: nil, width: W, height: H, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
  draw(ctx); return CIImage(cgImage: ctx.makeImage()!)
}
let boxRect = CGRect(x: bx, y: by, width: bw, height: bh)
let path = CGPath(roundedRect: boxRect, cornerWidth: cfg.radius, cornerHeight: cfg.radius, transform: nil)
let mask = cgLayer { c in c.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1)); c.addPath(path); c.fillPath() }
let shadow = cgLayer { c in
  c.setShadow(offset: CGSize(width: 0, height: -8), blur: 30, color: CGColor(red: 0.07, green: 0.07, blue: 0.06, alpha: 0.16))
  c.setFillColor(CGColor(red: 0.93, green: 0.92, blue: 0.9, alpha: 1)); c.addPath(path); c.fillPath() }
let border = cgLayer { c in
  c.setStrokeColor(CGColor(red: 0, green: 0, blue: 0, alpha: 0.10)); c.setLineWidth(1.5)
  c.addPath(CGPath(roundedRect: boxRect.insetBy(dx: 0.75, dy: 0.75), cornerWidth: cfg.radius - 0.75, cornerHeight: cfg.radius - 0.75, transform: nil)); c.strokePath() }
func faded(_ im: CIImage, _ a: Double) -> CIImage {
  a >= 0.999 ? im : im.applyingFilter("CIColorMatrix", parameters: ["inputAVector": CIVector(x: 0, y: 0, z: 0, w: CGFloat(a))])
}
// source crop: 16:9 window of the 1620x1080 recording, cropTop px below its top edge
let srcW = 1620.0, srcH = 1080.0, cropH = srcW * 9 / 16
let cropRect = CGRect(x: 0, y: srcH - cfg.cropTop - cropH, width: srcW, height: cropH)
let sc = bw / srcW
let camXf = CGAffineTransform(translationX: 0, y: -cropRect.minY).concatenating(CGAffineTransform(scaleX: sc, y: sc)).concatenating(CGAffineTransform(translationX: bx, y: by))

// ---- audio reader (the five recordings back to back); appended interleaved with the video
let areader = try! AVAssetReader(asset: comp)
areader.timeRange = CMTimeRange(start: startT, end: comp.duration)
let aout = AVAssetReaderAudioMixOutput(audioTracks: [ca], audioSettings: [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48000, AVNumberOfChannelsKey: 2,
  AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false])
areader.add(aout); areader.startReading()
var audioDone = false
var pendingA: CMSampleBuffer? = nil
// The recordings end ~3 s before the picture does. Tell the writer at once that no more audio is coming,
// or it keeps waiting for audio to interleave and stops accepting video frames (a silent stall).
func finishAudio() { if !audioDone { audioDone = true; ain.markAsFinished() } }
func pumpAudio(until limit: Double) {   // limit in output seconds
  while !audioDone {
    if pendingA == nil {
      guard let sb = aout.copyNextSampleBuffer() else { finishAudio(); break }
      var timing = CMSampleTimingInfo(); CMSampleBufferGetSampleTimingInfo(sb, at: 0, timingInfoOut: &timing)
      timing.presentationTimeStamp = timing.presentationTimeStamp - startT; timing.decodeTimeStamp = .invalid
      // per-speaker gain on 16-bit interleaved stereo, written into a fresh buffer
      let n = CMSampleBufferGetNumSamples(sb)
      let bb = CMSampleBufferGetDataBuffer(sb)!
      let bytes = n * 4
      var data = [Int16](repeating: 0, count: n * 2)
      data.withUnsafeMutableBytes { _ = CMBlockBufferCopyDataBytes(bb, atOffset: 0, dataLength: bytes, destination: $0.baseAddress!) }
      let t0 = CMSampleBufferGetPresentationTimeStamp(sb).seconds
      for i in 0..<n {
        let ts = t0 + Double(i) / 48000
        let k = max(0, (starts.lastIndex(where: { $0 <= ts }) ?? 0))
        let g = Float(pow(10, (cfg.gainDb?[k] ?? 0) / 20))
        for ch in 0..<2 { let v = Float(data[i * 2 + ch]) * g; data[i * 2 + ch] = Int16(max(-32767, min(32767, v))) }
      }
      var nb: CMBlockBuffer?
      CMBlockBufferCreateWithMemoryBlock(allocator: nil, memoryBlock: nil, blockLength: bytes, blockAllocator: nil, customBlockSource: nil, offsetToData: 0, dataLength: bytes, flags: kCMBlockBufferAssureMemoryNowFlag, blockBufferOut: &nb)
      data.withUnsafeBytes { _ = CMBlockBufferReplaceDataBytes(with: $0.baseAddress!, blockBuffer: nb!, offsetIntoDestination: 0, dataLength: bytes) }
      var tm = CMSampleTimingInfo(duration: CMTime(value: 1, timescale: 48000), presentationTimeStamp: timing.presentationTimeStamp, decodeTimeStamp: .invalid)
      var size = 4
      CMSampleBufferCreate(allocator: nil, dataBuffer: nb, dataReady: true, makeDataReadyCallback: nil, refcon: nil, formatDescription: CMSampleBufferGetFormatDescription(sb), sampleCount: n, sampleTimingEntryCount: 1, sampleTimingArray: &tm, sampleSizeEntryCount: 1, sampleSizeArray: &size, sampleBufferOut: &pendingA)
    }
    let pts = CMSampleBufferGetPresentationTimeStamp(pendingA!).seconds
    if pts > limit { break }
    if !ain.isReadyForMoreMediaData { break }
    ain.append(pendingA!); pendingA = nil
  }
}

let ci = CIContext()
let stdin = FileHandle.standardInput
func readN(_ n: Int) -> Data? { var d = Data(); while d.count < n { let c = stdin.readData(ofLength: n - d.count); if c.isEmpty { return nil }; d.append(c) }; return d }
var cur: CMSampleBuffer? = vout.copyNextSampleBuffer()
var nxt: CMSampleBuffer? = vout.copyNextSampleBuffer()
var frame: Int64 = 0
while let hdr = readN(4) {
  let len = Int(hdr.withUnsafeBytes { $0.load(as: UInt32.self).bigEndian })
  guard let jpg = readN(len), let src = CGImageSourceCreateWithData(jpg as CFData, nil), let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { break }
  let t = T0 + Double(frame) / Double(fps)
  while let n = nxt, CMSampleBufferGetPresentationTimeStamp(n).seconds <= t + 0.0005 { cur = n; nxt = vout.copyNextSampleBuffer() }
  var out = CIImage(cgImage: img)
  let alpha = t < total ? 1.0 : max(0, 1 - (t - total) / cfg.fadeOut)
  if alpha > 0, let s = cur, let pb = CMSampleBufferGetImageBuffer(s) {
    let cam = CIImage(cvPixelBuffer: pb).cropped(to: cropRect).transformed(by: camXf)
    out = faded(shadow, alpha).composited(over: out)
    out = cam.applyingFilter("CIBlendWithMask", parameters: [kCIInputBackgroundImageKey: out, kCIInputMaskImageKey: faded(mask, alpha)])
    out = faded(border, alpha).composited(over: out)
    // speaker's name tag: fades in just after each cut, fades out with the camera at the end
    if !tagImgs.isEmpty {
      let k = min(tagImgs.count - 1, starts.lastIndex(where: { $0 <= t + 1e-6 }) ?? 0)
      let ta = alpha * max(0, min(1, (t - starts[k] - 0.25) / 0.4))
      if ta > 0 { out = faded(tagImgs[k], ta).composited(over: out) }
    }
  }
  let tOut = Double(frame) / Double(fps)
  pumpAudio(until: tOut + 0.5)
  while !vin.isReadyForMoreMediaData { pumpAudio(until: tOut + 2); usleep(2000) }
  var opb: CVPixelBuffer?; CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &opb)
  ci.render(out.cropped(to: CGRect(x: 0, y: 0, width: W, height: H)), to: opb!)
  adaptor.append(opb!, withPresentationTime: CMTime(value: frame, timescale: fps))
  frame += 1
  if frame % 300 == 0 { FileHandle.standardError.write("composited \(frame)\n".data(using: .utf8)!) }
}
vin.markAsFinished()
let tEnd = T0 + Double(frame) / Double(fps)
// rest of the audio, up to the last video frame
while !audioDone { pumpAudio(until: tEnd - T0); if let p = pendingA, CMSampleBufferGetPresentationTimeStamp(p).seconds > tEnd - T0 { break }; usleep(1000) }

finishAudio()
let sem = DispatchSemaphore(value: 0)
writer.finishWriting { sem.signal() }; sem.wait()
print("done \(frame) frames (\(String(format: "%.2f", tEnd - T0)) s), recordings end at \(String(format: "%.3f", total)) s, status \(writer.status.rawValue) \(writer.error?.localizedDescription ?? "")")
