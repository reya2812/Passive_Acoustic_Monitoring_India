// Reads length-prefixed JPEG frames from stdin and writes an H.264 MP4.
// usage: encode <out.mp4> <fps> [audio.m4a]
import Foundation
import AVFoundation
import CoreImage
import ImageIO

let args = CommandLine.arguments
let outURL = URL(fileURLWithPath: args[1]); let fps = Int32(args[2])!
let audioURL: URL? = args.count > 3 ? URL(fileURLWithPath: args[3]) : nil
try? FileManager.default.removeItem(at: outURL)
let W = 1920, H = 1080
let writer = try! AVAssetWriter(outputURL: outURL, fileType: .mp4)
let vin = AVAssetWriterInput(mediaType: .video, outputSettings: [
  AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: W, AVVideoHeightKey: H,
  AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 10_000_000, AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel]])
vin.expectsMediaDataInRealTime = false
let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: vin, sourcePixelBufferAttributes: [
  kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey as String: W, kCVPixelBufferHeightKey as String: H])
writer.add(vin)
var ain: AVAssetWriterInput? = nil
var reader: AVAssetReader? = nil; var aout: AVAssetReaderTrackOutput? = nil
if let a = audioURL {
  let asset = AVURLAsset(url: a)
  let track = asset.tracks(withMediaType: .audio).first!
  reader = try! AVAssetReader(asset: asset)
  aout = AVAssetReaderTrackOutput(track: track, outputSettings: nil); reader!.add(aout!)
  ain = AVAssetWriterInput(mediaType: .audio, outputSettings: nil, sourceFormatHint: (track.formatDescriptions.first as! CMFormatDescription))
  writer.add(ain!)
}
writer.startWriting(); writer.startSession(atSourceTime: .zero)
let ci = CIContext()
let stdin = FileHandle.standardInput
func readN(_ n: Int) -> Data? { var d = Data(); while d.count < n { let c = stdin.readData(ofLength: n - d.count); if c.isEmpty { return nil }; d.append(c) }; return d }
var frame: Int64 = 0
while let hdr = readN(4) {
  let len = Int(hdr.withUnsafeBytes { $0.load(as: UInt32.self).bigEndian })
  guard let jpg = readN(len), let src = CGImageSourceCreateWithData(jpg as CFData, nil), let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { break }
  while !vin.isReadyForMoreMediaData { usleep(2000) }
  var pb: CVPixelBuffer?; CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &pb)
  ci.render(CIImage(cgImage: img), to: pb!)
  adaptor.append(pb!, withPresentationTime: CMTime(value: frame, timescale: fps))
  frame += 1
  if frame % 300 == 0 { FileHandle.standardError.write("encoded \(frame)\n".data(using: .utf8)!) }
}
vin.markAsFinished()
if let ain = ain, let reader = reader, let aout = aout {
  reader.startReading()
  while let sb = aout.copyNextSampleBuffer() { while !ain.isReadyForMoreMediaData { usleep(2000) }; ain.append(sb) }
  ain.markAsFinished()
}
let sem = DispatchSemaphore(value: 0)
writer.finishWriting { sem.signal() }; sem.wait()
print("done \(frame) frames, status \(writer.status.rawValue) \(writer.error?.localizedDescription ?? "")")
