import Foundation
import AVFoundation
import CoreImage
import ImageIO
import Darwin

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8)); exit(1)
}
func discover() -> [AVCaptureDevice] {
    var types: [AVCaptureDevice.DeviceType] = [.builtInWideAngleCamera]
    if #available(macOS 14.0, *) { types += [.external, .continuityCamera, .deskViewCamera] }
    else { types += [.externalUnknown] }
    let session = AVCaptureDevice.DiscoverySession(deviceTypes: types, mediaType: .video, position: .unspecified)
    RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.8))
    return session.devices.filter { $0.isConnected }.sorted { $0.uniqueID < $1.uniqueID }
}
final class Frames: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let context = CIContext(options: [.cacheIntermediates: false])
    var last = Date.distantPast
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        if Date().timeIntervalSince(last) < 1.0/25.0 { return }
        last = Date()
        guard let buffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        var image = CIImage(cvPixelBuffer: buffer)
        let scale = min(1.0, 640.0/image.extent.width)
        image = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        // A known mirrored source preserves the existing Python correction toggle.
        image = image.transformed(by: CGAffineTransform(a: -1, b: 0, c: 0, d: 1, tx: image.extent.width, ty: 0))
        guard let cg = context.createCGImage(image, from: image.extent) else { return }
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data, "public.jpeg" as CFString, 1, nil) else { return }
        CGImageDestinationAddImage(destination, cg, [kCGImageDestinationLossyCompressionQuality: 0.8] as CFDictionary)
        guard CGImageDestinationFinalize(destination) else { return }
        var length = UInt32(data.length).littleEndian
        let header = withUnsafeBytes(of: &length) { Data($0) }
        FileHandle.standardOutput.write(header)
        FileHandle.standardOutput.write(data as Data)
    }
}
func authorize() {
if AVCaptureDevice.authorizationStatus(for: .video) == .notDetermined {
    var answer: Bool? = nil
    AVCaptureDevice.requestAccess(for: .video) { answer = $0 }
    let until = Date(timeIntervalSinceNow: 60)
    while answer == nil && Date() < until { RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.05)) }
}
guard AVCaptureDevice.authorizationStatus(for: .video) == .authorized else {
    fail("В macOS запрещён доступ к камере. Разрешите Human Attention Camera или приложению запуска (обычно Терминал) доступ: Системные настройки → Конфиденциальность и безопасность → Камера.")
}
}
let args = CommandLine.arguments
if args.contains("--authorization-status") {
    let status = AVCaptureDevice.authorizationStatus(for: .video)
    let name = status == .authorized ? "authorized" : (status == .notDetermined ? "notDetermined" : "denied")
    print(name); exit(0)
}
if args.contains("--authorize") || args.contains("--capture") { authorize() }
let devices = discover()
if !args.contains("--capture") {
    let result = devices.enumerated().map { index, device in
        ["index": index, "id": device.uniqueID, "name": device.localizedName, "type": device.deviceType.rawValue] as [String: Any]
    }
    let data = try JSONSerialization.data(withJSONObject: result)
    FileHandle.standardOutput.write(data); FileHandle.standardOutput.write(Data([10])); exit(0)
}
guard let pos = args.firstIndex(of: "--capture"), args.count > pos + 1,
      let device = devices.first(where: { $0.uniqueID == args[pos+1] }) else {
    fail("Выбранная камера больше не обнаружена. Подключите iPhone и обновите список.")
}
let session = AVCaptureSession()
session.beginConfiguration()
if session.canSetSessionPreset(.vga640x480) { session.sessionPreset = .vga640x480 }
let input: AVCaptureDeviceInput
do { input = try AVCaptureDeviceInput(device: device) } catch { fail("Не удалось открыть камеру: \(error.localizedDescription)") }
guard session.canAddInput(input) else { fail("Камера занята или недоступна.") }
session.addInput(input)
let output = AVCaptureVideoDataOutput()
output.alwaysDiscardsLateVideoFrames = true
output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
let delegate = Frames()
output.setSampleBufferDelegate(delegate, queue: DispatchQueue(label: "human-attention.frames"))
guard session.canAddOutput(output) else { fail("Не удалось настроить поток камеры.") }
session.addOutput(output)
if let connection = output.connection(with: .video), connection.isVideoMirroringSupported {
    connection.automaticallyAdjustsVideoMirroring = false
    connection.isVideoMirrored = false
}
session.commitConfiguration()
let parent = getppid()
var stopped = false
signal(SIGTERM, SIG_IGN); signal(SIGINT, SIG_IGN); signal(SIGPIPE, SIG_IGN)
let terminate = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
terminate.setEventHandler { stopped = true }; terminate.resume()
let interrupt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
interrupt.setEventHandler { stopped = true }; interrupt.resume()
session.startRunning()
let startedAt = Date()
while !stopped && getppid() == parent {
    if !device.isConnected { fail("Камера отключена. Подключите iPhone и обновите список.") }
    if Date().timeIntervalSince(max(delegate.last, startedAt)) > 15 {
        fail("Камера не передаёт кадры. Закройте другие приложения с камерой iPhone и подключите её заново.")
    }
    RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.1))
}
session.stopRunning()
