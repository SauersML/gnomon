//! Stamps the build: a stored plan is read only by the build that wrote it. Cargo runs this again
//! whenever a file of the package changes.

fn main() {
    let seconds = std::time::UNIX_EPOCH.elapsed().expect("the clock is past 1970").as_secs();
    println!("cargo:rustc-env=GNOMON_BUILD_TIMESTAMP={seconds}");
}
