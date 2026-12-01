# 发布流程

项目通过 GitHub Actions 和 PyPI Trusted Publishing 发布。发布 GitHub Release 后，[Publish to PyPI](.github/workflows/publish.yml) 从标签构建 wheel 和源码包，检查元数据，再上传到 PyPI。

## 发布一个版本

1. 更新 [`src/biomed_parity/__init__.py`](src/biomed_parity/__init__.py) 中的 `__version__`。[`pyproject.toml`](pyproject.toml) 从该值读取包版本。
2. 提交并推送到 `main`，等待该提交的 [CI](https://github.com/xiangjiawei1234-prog/biomed-parity/actions/workflows/ci.yml) 通过。涉及数值计算的变更时，按 [复现步骤](docs/validation.md#复现) 完成相应的实时对照。
3. 为通过 CI 的提交创建 `v<版本号>` 标签，再发布 GitHub Release。发布前核对标签、包版本和提交对应关系。[GitHub Release 文档](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository)
4. 检查 [Publish to PyPI 工作流](https://github.com/xiangjiawei1234-prog/biomed-parity/actions/workflows/publish.yml)。成功后，在 [PyPI 项目页](https://pypi.org/project/biomed-parity/#files) 确认该版本的 wheel 和源码包，并在干净环境中安装指定版本，核对 `biomed_parity.__version__` 且运行 README 示例。

Release 标题使用版本号和本次用户可感知的主题。正文概括新增或变更的方法、修复、升级要求与验证结果，提供必要的详细文档链接。方法限制记录在相应的方法页。

## Trusted Publisher 配置

需要维护发布授权时，在 PyPI 上依次打开项目的 **Manage** 和 **Publishing**，核对下列配置。[PyPI 项目授权文档](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)

| 字段 | 值 |
| --- | --- |
| PyPI 项目 | `biomed-parity` |
| Repository owner | `xiangjiawei1234-prog` |
| Repository name | `biomed-parity` |
| Workflow name | `publish.yml` |
| Environment name | `pypi` |

## 重试与本地打包

上传失败时，先核对工作流日志和 PyPI 上已出现的文件。尚无文件上传时，可以重跑该工作流，或选择同一个标签手动运行 `Publish to PyPI`。若只缺部分分发包，核对版本和来源后补传缺失文件。PyPI 上已上传的分发文件不能覆盖，修正已经发布的内容须使用新版本。[PyPI 上传排错](https://docs.pypi.org/publishing/troubleshooting/)

要在本地检查发布包，从对应的发布提交构建到空目录。

```sh
artifacts=$(mktemp -d)
uv build --out-dir "$artifacts"
uvx twine check --strict "$artifacts"/*.whl "$artifacts"/*.tar.gz
```

需要使用 API token 补传时，从本地环境向 `uv publish` 提供 `UV_PUBLISH_TOKEN`，并指定待上传的文件。凭据只保存在本地的凭据存储中。
