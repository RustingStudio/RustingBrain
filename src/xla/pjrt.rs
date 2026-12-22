//! Safe wrapper over the PJRT C API, the interface every XLA device plugin
//! implements (CPU, CUDA, TPU): load a plugin, compile a StableHLO module,
//! move buffers to and from the device, execute.
//!
//! The bindings in `pjrt_sys.rs` come from `pjrt_c_api.h` (API 0.120). A
//! plugin accepts argument structures that are larger than the ones it was
//! built with, so an older plugin works; only functions that old plugins
//! already have are used here.

use super::pjrt_sys as sys;
use std::ptr::null_mut;

#[derive(Debug, thiserror::Error)]
#[error("PJRT: {0}")]
pub struct XlaError(pub String);

pub type Result<T> = std::result::Result<T, XlaError>;

/// Calls one API function with a zeroed argument structure plus the given
/// fields, and returns the structure with the function's outputs.
macro_rules! call {
    ($api:expr, $function:ident, $args:ident { $($field:ident: $value:expr),* $(,)? }) => {{
        let mut args: sys::$args = unsafe { std::mem::zeroed() };
        args.struct_size = size_of::<sys::$args>();
        $(args.$field = $value;)*
        match $api.$function {
            Some(function) => check($api, unsafe { function(&mut args) }).map(|()| args),
            None => Err(XlaError(concat!("the plugin has no ", stringify!($function)).into())),
        }
    }};
}

fn check(api: &sys::PJRT_Api, error: *mut sys::PJRT_Error) -> Result<()> {
    if error.is_null() {
        return Ok(());
    }
    let mut message: sys::PJRT_Error_Message_Args = unsafe { std::mem::zeroed() };
    message.struct_size = size_of::<sys::PJRT_Error_Message_Args>();
    message.error = error;
    let mut destroy: sys::PJRT_Error_Destroy_Args = unsafe { std::mem::zeroed() };
    destroy.struct_size = size_of::<sys::PJRT_Error_Destroy_Args>();
    destroy.error = error;
    let text = unsafe {
        api.PJRT_Error_Message.expect("PJRT_Error_Message")(&mut message);
        let bytes = std::slice::from_raw_parts(message.message.cast::<u8>(), message.message_size);
        let text = String::from_utf8_lossy(bytes).into_owned();
        api.PJRT_Error_Destroy.expect("PJRT_Error_Destroy")(&mut destroy);
        text
    };
    Err(XlaError(text))
}

/// Waits for an event and frees it.
fn finish(api: &sys::PJRT_Api, event: *mut sys::PJRT_Event) -> Result<()> {
    if event.is_null() {
        return Ok(());
    }
    let awaited = call!(
        api,
        PJRT_Event_Await,
        PJRT_Event_Await_Args { event: event }
    );
    call!(
        api,
        PJRT_Event_Destroy,
        PJRT_Event_Destroy_Args { event: event }
    )?;
    awaited.map(|_| ())
}

/// A host element type that a device buffer can hold.
pub trait Element: Copy + Default {
    #[doc(hidden)]
    const TYPE: sys::PJRT_Buffer_Type;
}
impl Element for f32 {
    const TYPE: sys::PJRT_Buffer_Type = sys::PJRT_Buffer_Type_F32;
}
impl Element for i32 {
    const TYPE: sys::PJRT_Buffer_Type = sys::PJRT_Buffer_Type_S32;
}

/// One loaded plugin and its client. Lives for the rest of the process: the
/// plugin is never unloaded, so buffers and executables may outlive this value.
pub struct Client {
    api: &'static sys::PJRT_Api,
    raw: *mut sys::PJRT_Client,
    devices: Vec<*mut sys::PJRT_Device>,
}

// A PJRT client, its buffers and its executables may be used from any thread.
unsafe impl Send for Client {}
unsafe impl Send for Buffer {}
unsafe impl Send for Executable {}

impl Client {
    /// Loads the plugin (a `pjrt_c_api_*_plugin.so` or `libtpu.so`).
    pub fn load(plugin: &str) -> Result<Self> {
        let failed = |e: libloading::Error| XlaError(format!("{plugin}: {e}"));
        let library = unsafe { libloading::Library::new(plugin) }.map_err(failed)?;
        let api: &'static sys::PJRT_Api = unsafe {
            let get = library
                .get::<unsafe extern "C" fn() -> *const sys::PJRT_Api>(b"GetPjrtApi\0")
                .map_err(failed)?;
            &*get()
        };
        std::mem::forget(library);
        call!(api, PJRT_Plugin_Initialize, PJRT_Plugin_Initialize_Args {})?;
        let raw = call!(api, PJRT_Client_Create, PJRT_Client_Create_Args {})?.client;
        let listed = call!(
            api,
            PJRT_Client_AddressableDevices,
            PJRT_Client_AddressableDevices_Args { client: raw }
        )?;
        let devices = unsafe {
            std::slice::from_raw_parts(listed.addressable_devices, listed.num_addressable_devices)
        }
        .to_vec();
        Ok(Self { api, raw, devices })
    }

    /// "cpu", "cuda", "tpu".
    pub fn platform(&self) -> Result<String> {
        let name = call!(
            self.api,
            PJRT_Client_PlatformName,
            PJRT_Client_PlatformName_Args { client: self.raw }
        )?;
        let bytes = unsafe {
            std::slice::from_raw_parts(name.platform_name.cast::<u8>(), name.platform_name_size)
        };
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    pub fn device_count(&self) -> usize {
        self.devices.len()
    }

    /// Compiles a StableHLO module given as text. `main` is the entry point.
    pub fn compile(&self, mlir: &str) -> Result<Executable> {
        let mut program: sys::PJRT_Program = unsafe { std::mem::zeroed() };
        program.struct_size = size_of::<sys::PJRT_Program>();
        program.code = mlir.as_ptr() as *mut _;
        program.code_size = mlir.len();
        program.format = c"mlir".as_ptr();
        program.format_size = 4;
        // xla.CompileOptionsProto { executable_build_options { num_replicas: 1
        // num_partitions: 1 } compile_portable_executable: true }: one program
        // that runs on whichever device `run` names.
        let options: [u8; 8] = [0x1a, 0x04, 0x20, 0x01, 0x28, 0x01, 0x20, 0x01];
        let raw = call!(
            self.api,
            PJRT_Client_Compile,
            PJRT_Client_Compile_Args {
                client: self.raw,
                program: &program,
                compile_options: options.as_ptr().cast(),
                compile_options_size: options.len(),
            }
        )?
        .executable;
        let inner = call!(
            self.api,
            PJRT_LoadedExecutable_GetExecutable,
            PJRT_LoadedExecutable_GetExecutable_Args {
                loaded_executable: raw
            }
        )?
        .executable;
        let outputs = call!(
            self.api,
            PJRT_Executable_NumOutputs,
            PJRT_Executable_NumOutputs_Args { executable: inner }
        )?
        .num_outputs;
        call!(
            self.api,
            PJRT_Executable_Destroy,
            PJRT_Executable_Destroy_Args { executable: inner }
        )?;
        Ok(Executable {
            api: self.api,
            raw,
            outputs,
        })
    }

    /// Copies host data to a new buffer on the given device.
    pub fn buffer<T: Element>(&self, data: &[T], dims: &[usize], device: usize) -> Result<Buffer> {
        assert_eq!(
            data.len(),
            dims.iter().product::<usize>(),
            "data does not fill {dims:?}"
        );
        let dims: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
        let made = call!(
            self.api,
            PJRT_Client_BufferFromHostBuffer,
            PJRT_Client_BufferFromHostBuffer_Args {
                client: self.raw,
                data: data.as_ptr().cast(),
                type_: T::TYPE,
                dims: dims.as_ptr(),
                num_dims: dims.len(),
                host_buffer_semantics: sys::PJRT_HostBufferSemantics_kImmutableOnlyDuringCall,
                device: self.devices[device],
            }
        )?;
        let buffer = Buffer {
            api: self.api,
            raw: made.buffer,
            device: self.devices[device],
        };
        finish(self.api, made.done_with_host_buffer)?;
        Ok(buffer)
    }
}

/// A tensor on a device.
pub struct Buffer {
    api: &'static sys::PJRT_Api,
    raw: *mut sys::PJRT_Buffer,
    device: *mut sys::PJRT_Device,
}

impl Buffer {
    pub fn dims(&self) -> Result<Vec<usize>> {
        let dims = call!(
            self.api,
            PJRT_Buffer_Dimensions,
            PJRT_Buffer_Dimensions_Args { buffer: self.raw }
        )?;
        Ok(
            unsafe { std::slice::from_raw_parts(dims.dims, dims.num_dims) }
                .iter()
                .map(|&d| d as usize)
                .collect(),
        )
    }

    /// Copies the buffer to the host, waiting for the computation behind it.
    /// The plugin refuses a `T` that is narrower than the buffer's elements.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        let mut data = vec![T::default(); self.dims()?.iter().product()];
        let copy = call!(
            self.api,
            PJRT_Buffer_ToHostBuffer,
            PJRT_Buffer_ToHostBuffer_Args {
                src: self.raw,
                dst: data.as_mut_ptr().cast(),
                dst_size: size_of_val(&data[..]),
            }
        )?;
        finish(self.api, copy.event)?;
        Ok(data)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let _ = call!(
            self.api,
            PJRT_Buffer_Destroy,
            PJRT_Buffer_Destroy_Args { buffer: self.raw }
        );
    }
}

/// A compiled program.
pub struct Executable {
    api: &'static sys::PJRT_Api,
    raw: *mut sys::PJRT_LoadedExecutable,
    outputs: usize,
}

impl Executable {
    /// Runs the program on the device that holds the arguments (all on one
    /// device) and returns its outputs without waiting for them.
    pub fn run(&self, arguments: &[&Buffer]) -> Result<Vec<Buffer>> {
        let device = arguments.first().map_or(null_mut(), |b| b.device);
        let arguments: Vec<*mut sys::PJRT_Buffer> = arguments.iter().map(|b| b.raw).collect();
        let argument_lists = [arguments.as_ptr()];
        let mut outputs = vec![null_mut(); self.outputs];
        let output_lists = [outputs.as_mut_ptr()];
        let mut options: sys::PJRT_ExecuteOptions = unsafe { std::mem::zeroed() };
        options.struct_size = size_of::<sys::PJRT_ExecuteOptions>();
        call!(
            self.api,
            PJRT_LoadedExecutable_Execute,
            PJRT_LoadedExecutable_Execute_Args {
                executable: self.raw,
                options: &mut options,
                argument_lists: argument_lists.as_ptr(),
                num_devices: 1,
                num_args: arguments.len(),
                output_lists: output_lists.as_ptr(),
                execute_device: device,
            }
        )?;
        Ok(outputs
            .into_iter()
            .map(|raw| Buffer {
                api: self.api,
                raw,
                device,
            })
            .collect())
    }
}

impl Drop for Executable {
    fn drop(&mut self) {
        let _ = call!(
            self.api,
            PJRT_LoadedExecutable_Destroy,
            PJRT_LoadedExecutable_Destroy_Args {
                executable: self.raw
            }
        );
    }
}
