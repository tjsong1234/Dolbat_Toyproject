from glob import glob

from setuptools import setup

setup(
    name="dolbat_sim",
    version="0.1.0",
    packages=["dolbat_sim"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/dolbat_sim"]),
        ("share/dolbat_sim", ["package.xml"]),
        ("share/dolbat_sim/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="tjsong1234",
    maintainer_email="tjsong1234@users.noreply.github.com",
    description="Camera-driven Webots simulation for the Dolbat ROS2 pipeline",
    license="UNLICENSED",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["sim_driver = dolbat_sim.driver:main"]},
)
