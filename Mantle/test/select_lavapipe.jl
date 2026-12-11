if get(ENV, "MANTLE_TEST_LAVAPIPE", "false") == "true"
    using Lavapipe_jll
    import Mantle
    Mantle.defaultdevice!("llvmpipe")
end
